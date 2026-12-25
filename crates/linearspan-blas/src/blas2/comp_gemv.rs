//! Compensated matrix-vector multiplication ([`compensated_gemv_into`],
//! [`compensated_gemv_t_into`], [`compensated_symv_lower_into`]) combining four-lane
//! Ogita–Rump–Oishi `Dot2` accumulation with exact fixed-point triple-product replay on heavy
//! cancellation or extreme scales.

use linearspan_core::{
    Error, MatRef, Result, exact::sum_triple_products, validate_finite_slice_named,
    validate_square_mat,
};

use crate::blas1::with_fma;
use crate::products::{ordinary, ordinary_matrix, ordinary_slice};

#[inline(always)]
fn dot2_scaled_step(s: &mut f64, c: &mut f64, m: &mut f64, alpha: f64, a_ij: f64, x_j: f64) {
    let p = a_ij * x_j;
    let ep = a_ij.mul_add(x_j, -p);
    let (q, eq) = if alpha == 1.0 {
        (p, ep)
    } else {
        let q_hi = alpha * p;
        let q_lo1 = alpha.mul_add(p, -q_hi);
        (q_hi, alpha.mul_add(ep, q_lo1))
    };
    let t = *s + q;
    let v = t - *s;
    let es = (*s - (t - v)) + (q - v);
    *s = t;
    *c += eq + es;
    *m += q.abs();
}

#[inline(always)]
fn merge_dot2(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

#[inline(always)]
fn dot2_row_slice(row: &[f64], alpha: f64, x: &[f64], beta: f64, old_yi: f64) -> (f64, f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];

    let (chunks_a, rem_a) = row.as_chunks::<4>();
    let (chunks_x, rem_x) = x.as_chunks::<4>();
    for (ca, cx) in chunks_a.iter().zip(chunks_x) {
        for k in 0..4 {
            dot2_scaled_step(&mut s[k], &mut c[k], &mut m[k], alpha, ca[k], cx[k]);
        }
    }
    for (k, (&aij, &xj)) in rem_a.iter().zip(rem_x).enumerate() {
        dot2_scaled_step(&mut s[k], &mut c[k], &mut m[k], alpha, aij, xj);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (mut sum, mut comp) = merge_dot2(l01, l23);
    let mut mag = (m[0] + m[1]) + (m[2] + m[3]);

    if beta != 0.0 {
        dot2_scaled_step(&mut sum, &mut comp, &mut mag, 1.0, beta, old_yi);
    }
    (sum + comp, mag)
}

#[inline(always)]
fn dot2_row_strided(
    op: MatRef<'_, f64>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> (f64, f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];

    let n = x.len();
    let chunks = n / 4;
    for blk in 0..chunks {
        let base = blk * 4;
        for k in 0..4 {
            dot2_scaled_step(
                &mut s[k],
                &mut c[k],
                &mut m[k],
                alpha,
                op[(i, base + k)],
                x[base + k],
            );
        }
    }
    let rem_base = chunks * 4;
    for k in 0..(n - rem_base) {
        let j = rem_base + k;
        dot2_scaled_step(&mut s[k], &mut c[k], &mut m[k], alpha, op[(i, j)], x[j]);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let (mut sum, mut comp) = merge_dot2(l01, l23);
    let mut mag = (m[0] + m[1]) + (m[2] + m[3]);

    if beta != 0.0 {
        dot2_scaled_step(&mut sum, &mut comp, &mut mag, 1.0, beta, old_yi);
    }
    (sum + comp, mag)
}

fn eval_row_fast(
    op: MatRef<'_, f64>,
    row_major: Option<(&[f64], usize)>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> Option<f64> {
    let n = x.len();
    let (total, mag) = with_fma(
        #[inline(always)]
        || {
            if let Some((data, rs)) = row_major {
                dot2_row_slice(&data[i * rs..i * rs + n], alpha, x, beta, old_yi)
            } else {
                dot2_row_strided(op, i, alpha, x, beta, old_yi)
            }
        },
    );

    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    const COND_POW2: f64 = f64::from_bits((1023 + 44) << 52);
    const COND_GEN: f64 = f64::from_bits((1023 + 42) << 52);

    let alpha_is_pow2 = (alpha.to_bits() & ((1_u64 << 52) - 1)) == 0;
    let cond_scale = if alpha_is_pow2 { COND_POW2 } else { COND_GEN };
    let abs_total = total.abs();
    let steps = (n / 4 + 5) as f64;
    if (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= cond_scale * abs_total
    {
        return Some(total);
    }

    if total == 0.0 && mag == 0.0 && (beta == 0.0 || old_yi == 0.0) {
        let all_zero_terms = if let Some((data, rs)) = row_major {
            data[i * rs..i * rs + n]
                .iter()
                .zip(x)
                .all(|(&aij, &xj)| aij == 0.0 || xj == 0.0)
        } else {
            (0..n).all(|j| op[(i, j)] == 0.0 || x[j] == 0.0)
        };
        if all_zero_terms {
            return Some(0.0);
        }
    }
    None
}

#[cold]
fn eval_row_exact(
    op: MatRef<'_, f64>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> Result<f64> {
    let terms = x.iter().enumerate().map(|(j, &xj)| [alpha, op[(i, j)], xj]);
    let old = (beta != 0.0).then_some([beta, old_yi, 1.0]);
    sum_triple_products(terms.chain(old))
}

fn compensated_gemv_checked<const TRANS: bool>(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    super::check_gemv::<TRANS>(a, x.len(), Some(y.len()))?;
    validate_finite_slice_named("beta", &[beta])?;
    validate_finite_slice_named("alpha", &[alpha])?;

    // Validate all entries of `a` (canonical column-major index) and `x` up front so even
    // `NaN * 0.0` or `±Inf * 0.0` fails closed with `Error::NonFiniteInput`.
    let ord_a = ordinary_matrix("a", a, false)?;
    let ord_x = ordinary_slice("x", x)?;
    let ord_y = if beta != 0.0 {
        ordinary_slice("y", y)?
    } else {
        true
    };

    if y.is_empty() {
        return Ok(());
    }
    if x.is_empty() || alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
            return Ok(());
        }
        if beta != 1.0 {
            for &yi in y.iter() {
                let z = beta * yi;
                if !z.is_finite() || (yi != 0.0 && z == 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: "compensated GEMV scaled destination outside finite f64 range"
                            .to_owned(),
                    });
                }
            }
            for yi in y.iter_mut() {
                *yi *= beta;
            }
        }
        return Ok(());
    }

    let op = if TRANS { a.transpose() } else { a };
    let all_ordinary =
        ordinary(alpha) && ord_a && ord_x && (beta == 0.0 || (ordinary(beta) && ord_y));

    if !all_ordinary {
        for commit in [false, true] {
            for (i, yi) in y.iter_mut().enumerate() {
                let old = if beta == 0.0 { 0.0 } else { *yi };
                let val = eval_row_exact(op, i, alpha, x, beta, old)?;
                if commit {
                    *yi = val;
                }
            }
        }
        return Ok(());
    }

    if crate::simd::try_compensated_gemv_avx2(op, alpha, x, beta, y, |i, old| {
        eval_row_exact(op, i, alpha, x, beta, old)
    })? {
        return Ok(());
    }

    let row_major = op.try_strided_row_major();
    for (i, yi) in y.iter_mut().enumerate() {
        let old = if beta == 0.0 { 0.0 } else { *yi };
        *yi = match eval_row_fast(op, row_major, i, alpha, x, beta, old) {
            Some(val) => val,
            None => eval_row_exact(op, i, alpha, x, beta, old)?,
        };
    }
    Ok(())
}

/// Compute $y \leftarrow \beta y + \alpha A x$ in place using compensated `Dot2` accumulation and
/// exact triple-product replay on heavy cancellation or extreme scales, with strictly `0` heap
/// allocations.
///
/// Shares the exact `(beta, y, alpha, a, x)` parameter order of [`super::gemv_into`]. When
/// `beta == 0.0`, pre-existing entries in `y` (including `NaN` or `±Inf`) are overwritten without
/// multiplying by `0.0`. Unlike [`super::gemv_into`], every entry of `a` and `x` is validated up
/// front so `NaN * 0.0` and `±Inf * 0.0` always fail closed with [`Error::NonFiniteInput`], and
/// cancellation across both $A x$ and $\beta y$ (e.g. $\alpha (A x)_i + \beta y_i$ cancelling
/// leading digits or intermediate overflows) is recovered accurately.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::compensated_gemv_into;
/// use linearspan_core::{Error, MatRef};
///
/// let row = [1e20, 1.0, -1e20];
/// let a = MatRef::from_row_major_slice(&row, 1, 3)?;
/// let mut y = [f64::NAN];
/// compensated_gemv_into(0.0, &mut y, 1.0, a, &[1.0, 1.0, 1.0])?;
/// assert_eq!(y, [1.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if `beta`,
/// `alpha`, `a`, `x`, or (when `beta != 0.0`) `y` contains `NaN` or `±Inf`, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or is
/// mathematically nonzero yet underflows to `0.0` (leaving `y` unmodified).
pub fn compensated_gemv_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    compensated_gemv_checked::<false>(beta, y, alpha, a, x)
}

/// Compute $y \leftarrow \beta y + \alpha A^\top x$ in place using compensated `Dot2` accumulation
/// and exact triple-product replay on heavy cancellation or extreme scales, with strictly `0` heap
/// allocations.
///
/// Shares the exact `(beta, y, alpha, a, x)` parameter order of [`super::gemv_t_into`]. When
/// `beta == 0.0`, pre-existing entries in `y` are overwritten without multiplying by `0.0`.
/// Non-finite entries in `a` always report the caller's canonical column-major index in `a`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas2::compensated_gemv_t_into;
/// use linearspan_core::{Error, MatRef};
///
/// let col = [1e20, 1.0, -1e20];
/// let a = MatRef::from_col_major_slice(&col, 3, 1)?;
/// let mut y = [f64::NAN];
/// compensated_gemv_t_into(0.0, &mut y, 1.0, a, &[1.0, 1.0, 1.0])?;
/// assert_eq!(y, [1.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `x.len() != a.nrows()` or `y.len() != a.ncols()`,
/// [`Error::InvalidInput`] on logical matrix size overflow, [`Error::NonFiniteInput`] if `beta`,
/// `alpha`, `a`, `x`, or (when `beta != 0.0`) `y` contains `NaN` or `±Inf`, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or is
/// mathematically nonzero yet underflows to `0.0` (leaving `y` unmodified).
pub fn compensated_gemv_t_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    compensated_gemv_checked::<true>(beta, y, alpha, a, x)
}

/// L1d-resident stack window height (`512` rows -> `3 * 512 * 8 = 12 KiB` in production; `32` rows
/// under Miri so `n > 32` exercises multi-window strip-mining) for zero-allocation
/// [`compensated_symv_lower_into`].
#[cfg(not(miri))]
const SYM_EFT_WINDOW: usize = 512;
#[cfg(miri)]
const SYM_EFT_WINDOW: usize = 32;

#[inline(always)]
fn dot2_unscaled_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let p = x * y;
    let ep = x.mul_add(y, -p);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn dot2_sym_step(s: &mut f64, c: &mut f64, m: &mut f64, alpha: f64, a_ij: f64, x_j: f64) {
    if alpha == 1.0 {
        dot2_unscaled_step(s, c, m, a_ij, x_j);
    } else if alpha == -1.0 {
        dot2_unscaled_step(s, c, m, -a_ij, x_j);
    } else {
        dot2_scaled_step(s, c, m, alpha, a_ij, x_j);
    }
}

/// Pure-safe `f64::mul_add` scalar reference paired `0`-ULP identically with
/// `x86_avx2_eft::try_sym_eft_segment_avx2`.
#[inline]
fn sym_eft_segment_dispatch(
    alpha: f64,
    x_piv: f64,
    a_seg: &[f64],
    x_seg: &[f64],
    s_seg: &mut [f64],
    c_seg: &mut [f64],
    m_seg: &mut [f64],
) -> (f64, f64, f64) {
    if let Some(res) =
        crate::simd::try_sym_eft_segment_avx2(alpha, x_piv, a_seg, x_seg, s_seg, c_seg, m_seg)
    {
        return res;
    }
    with_fma(
        #[inline(always)]
        || {
            let mut ds = [0.0_f64; 4];
            let mut dc = [0.0_f64; 4];
            let mut dm = [0.0_f64; 4];
            let (ca, ra) = a_seg.as_chunks::<4>();
            let (cx, rx) = x_seg.as_chunks::<4>();
            let (cs, rs) = s_seg.as_chunks_mut::<4>();
            let (cc, rc) = c_seg.as_chunks_mut::<4>();
            let (cm, rm) = m_seg.as_chunks_mut::<4>();

            for ((((a4, x4), s4), c4), m4) in ca.iter().zip(cx).zip(cs).zip(cc).zip(cm) {
                for k in 0..4 {
                    dot2_sym_step(&mut ds[k], &mut dc[k], &mut dm[k], alpha, a4[k], x4[k]);
                    dot2_sym_step(&mut s4[k], &mut c4[k], &mut m4[k], alpha, a4[k], x_piv);
                }
            }
            for (k, &ak) in ra.iter().enumerate() {
                dot2_sym_step(&mut ds[k], &mut dc[k], &mut dm[k], alpha, ak, rx[k]);
                dot2_sym_step(&mut rs[k], &mut rc[k], &mut rm[k], alpha, ak, x_piv);
            }
            let l01 = merge_dot2((ds[0], dc[0]), (ds[1], dc[1]));
            let l23 = merge_dot2((ds[2], dc[2]), (ds[3], dc[3]));
            let (dot_s, dot_c) = merge_dot2(l01, l23);
            let dot_m = (dm[0] + dm[1]) + (dm[2] + dm[3]);
            (dot_s, dot_c, dot_m)
        },
    )
}

/// Pure AXPY-only `Dot2` sweep used when strip-mining `n > SYM_EFT_WINDOW` without heap allocation.
#[inline]
fn sym_eft_axpy_only(
    alpha: f64,
    x_piv: f64,
    a_seg: &[f64],
    s_seg: &mut [f64],
    c_seg: &mut [f64],
    m_seg: &mut [f64],
) {
    // Reuse the dispatched segment kernel against `a_seg` itself for `x_seg` is avoided so we do
    // not touch extra loads; still runs `0`-ULP identically to elementwise `dot2_sym_step`.
    with_fma(
        #[inline(always)]
        || {
            for (((&ak, sv), cv), mv) in a_seg.iter().zip(s_seg).zip(c_seg).zip(m_seg) {
                dot2_sym_step(sv, cv, mv, alpha, ak, x_piv);
            }
        },
    );
}

#[inline]
fn sym_eft_dot_only(alpha: f64, a_seg: &[f64], x_seg: &[f64]) -> (f64, f64, f64) {
    with_fma(
        #[inline(always)]
        || {
            let mut ds = [0.0_f64; 4];
            let mut dc = [0.0_f64; 4];
            let mut dm = [0.0_f64; 4];
            let (ca, ra) = a_seg.as_chunks::<4>();
            let (cx, rx) = x_seg.as_chunks::<4>();
            for (a4, x4) in ca.iter().zip(cx) {
                for k in 0..4 {
                    dot2_sym_step(&mut ds[k], &mut dc[k], &mut dm[k], alpha, a4[k], x4[k]);
                }
            }
            for (k, (&ak, &xk)) in ra.iter().zip(rx).enumerate() {
                dot2_sym_step(&mut ds[k], &mut dc[k], &mut dm[k], alpha, ak, xk);
            }
            let l01 = merge_dot2((ds[0], dc[0]), (ds[1], dc[1]));
            let l23 = merge_dot2((ds[2], dc[2]), (ds[3], dc[3]));
            let (dot_s, dot_c) = merge_dot2(l01, l23);
            let dot_m = (dm[0] + dm[1]) + (dm[2] + dm[3]);
            (dot_s, dot_c, dot_m)
        },
    )
}

/// Evaluate the compensated symmetric-lower EFT accumulation for rows `b0..b0 + br` into
/// `(s_win, c_win, m_win)` (`len == br`), folding `beta * y_win[r]` into each row before writing
/// `s_win[r] = sum + comp` and `m_win[r] = mag`.
///
/// Reads **strictly the lower triangle** (`i >= j`) of `a_sym`. When `b0 == 0 && br == n` (always
/// true for `n <= 512` and for [`compensated_sym_lower_residual_eft`]), executes a single fused
/// AVX2+FMA pass over every contiguous lower column (or lower row when row-major).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal windowed symmetric-lower EFT kernel shares one zero-alloc engine across symv and Cholesky refinement."
)]
fn eval_sym_lower_window_eft(
    a_sym: MatRef<'_, f64>,
    alpha: f64,
    x: &[f64],
    beta: f64,
    y_win: &[f64],
    b0: usize,
    s_win: &mut [f64],
    c_win: &mut [f64],
    m_win: &mut [f64],
) {
    let n = x.len();
    let br = s_win.len();
    let b1 = b0 + br;
    s_win.fill(0.0);
    c_win.fill(0.0);
    m_win.fill(0.0);

    if let Some((data, cs)) = a_sym.try_strided_col_major() {
        for j in 0..b0 {
            let col_win = &data[j * cs + b0..j * cs + b1];
            sym_eft_axpy_only(alpha, x[j], col_win, s_win, c_win, m_win);
        }
        for j in b0..b1 {
            let loc = j - b0;
            let xj = x[j];
            let a_jj = data[j * cs + j];
            with_fma(
                #[inline(always)]
                || {
                    dot2_sym_step(
                        &mut s_win[loc],
                        &mut c_win[loc],
                        &mut m_win[loc],
                        alpha,
                        a_jj,
                        xj,
                    );
                },
            );
            if j + 1 < b1 {
                let len_in = b1 - (j + 1);
                let (ds1, dc1, dm1) = sym_eft_segment_dispatch(
                    alpha,
                    xj,
                    &data[j * cs + j + 1..j * cs + b1],
                    &x[j + 1..b1],
                    &mut s_win[loc + 1..loc + 1 + len_in],
                    &mut c_win[loc + 1..loc + 1 + len_in],
                    &mut m_win[loc + 1..loc + 1 + len_in],
                );
                let (ns, nc) = merge_dot2((s_win[loc], c_win[loc]), (ds1, dc1));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm1;
            }
            if b1 < n {
                let (ds2, dc2, dm2) =
                    sym_eft_dot_only(alpha, &data[j * cs + b1..j * cs + n], &x[b1..n]);
                let (ns, nc) = merge_dot2((s_win[loc], c_win[loc]), (ds2, dc2));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm2;
            }
        }
    } else if let Some((data, rs)) = a_sym.try_strided_row_major() {
        for i in b0..b1 {
            let loc = i - b0;
            let xi = x[i];
            let row = &data[i * rs..i * rs + i + 1];
            if b0 > 0 {
                let (ds0, dc0, dm0) = sym_eft_dot_only(alpha, &row[..b0], &x[..b0]);
                let (ns, nc) = merge_dot2((s_win[loc], c_win[loc]), (ds0, dc0));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm0;
            }
            if loc > 0 {
                let (ds1, dc1, dm1) = sym_eft_segment_dispatch(
                    alpha,
                    xi,
                    &row[b0..i],
                    &x[b0..i],
                    &mut s_win[..loc],
                    &mut c_win[..loc],
                    &mut m_win[..loc],
                );
                let (ns, nc) = merge_dot2((s_win[loc], c_win[loc]), (ds1, dc1));
                s_win[loc] = ns;
                c_win[loc] = nc;
                m_win[loc] += dm1;
            }
            with_fma(
                #[inline(always)]
                || {
                    dot2_sym_step(
                        &mut s_win[loc],
                        &mut c_win[loc],
                        &mut m_win[loc],
                        alpha,
                        row[i],
                        xi,
                    );
                },
            );
        }
        for i in b1..n {
            let row_win = &data[i * rs + b0..i * rs + b1];
            sym_eft_axpy_only(alpha, x[i], row_win, s_win, c_win, m_win);
        }
    } else {
        // General strided fallback (reads strictly `r >= c` in canonical column-sweep order).
        with_fma(
            #[inline(always)]
            || {
                for j in 0..b0 {
                    let xj = x[j];
                    for loc in 0..br {
                        dot2_sym_step(
                            &mut s_win[loc],
                            &mut c_win[loc],
                            &mut m_win[loc],
                            alpha,
                            a_sym[(b0 + loc, j)],
                            xj,
                        );
                    }
                }
                for j in b0..b1 {
                    let loc = j - b0;
                    let xj = x[j];
                    dot2_sym_step(
                        &mut s_win[loc],
                        &mut c_win[loc],
                        &mut m_win[loc],
                        alpha,
                        a_sym[(j, j)],
                        xj,
                    );
                    let mut ds = [0.0_f64; 4];
                    let mut dc = [0.0_f64; 4];
                    let mut dm = [0.0_f64; 4];
                    for (idx, r) in ((j + 1)..n).enumerate() {
                        let lane = idx & 3;
                        let arj = a_sym[(r, j)];
                        dot2_sym_step(
                            &mut ds[lane],
                            &mut dc[lane],
                            &mut dm[lane],
                            alpha,
                            arj,
                            x[r],
                        );
                        if r < b1 {
                            let rloc = r - b0;
                            dot2_sym_step(
                                &mut s_win[rloc],
                                &mut c_win[rloc],
                                &mut m_win[rloc],
                                alpha,
                                arj,
                                xj,
                            );
                        }
                    }
                    let l01 = merge_dot2((ds[0], dc[0]), (ds[1], dc[1]));
                    let l23 = merge_dot2((ds[2], dc[2]), (ds[3], dc[3]));
                    let (dot_s, dot_c) = merge_dot2(l01, l23);
                    let dot_m = (dm[0] + dm[1]) + (dm[2] + dm[3]);
                    let (ns, nc) = merge_dot2((s_win[loc], c_win[loc]), (dot_s, dot_c));
                    s_win[loc] = ns;
                    c_win[loc] = nc;
                    m_win[loc] += dot_m;
                }
            },
        );
    }

    with_fma(
        #[inline(always)]
        || {
            for r in 0..br {
                if beta != 0.0 {
                    dot2_scaled_step(
                        &mut s_win[r],
                        &mut c_win[r],
                        &mut m_win[r],
                        1.0,
                        beta,
                        y_win[r],
                    );
                }
                s_win[r] += c_win[r];
            }
        },
    );
}

#[cold]
fn eval_sym_row_exact(
    a_sym: MatRef<'_, f64>,
    i: usize,
    alpha: f64,
    x: &[f64],
    beta: f64,
    old_yi: f64,
) -> Result<f64> {
    let terms = x
        .iter()
        .enumerate()
        .map(|(j, &xj)| [alpha, a_sym[(i.max(j), i.min(j))], xj]);
    let old = (beta != 0.0).then_some([beta, old_yi, 1.0]);
    sum_triple_products(terms.chain(old))
}

#[inline]
fn certify_sym_row(
    total: f64,
    mag: f64,
    n: usize,
    cond_scale: f64,
    beta: f64,
    old_yi: f64,
) -> Option<f64> {
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);

    let abs_total = total.abs();
    let steps = (n + 5) as f64;
    if (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= cond_scale * abs_total
    {
        return Some(total);
    }
    if total == 0.0 && mag == 0.0 && (beta == 0.0 || old_yi == 0.0) {
        return Some(0.0);
    }
    None
}

/// Compute symmetric matrix-vector product $y \leftarrow \beta y + \alpha A x$ in place using
/// single-pass lower-triangle compensated `Dot2` accumulation and exact triple-product replay on
/// heavy cancellation or extreme scales, with strictly `0` heap allocations.
///
/// Reads **only the lower triangle** ($i \ge j$) of `a_sym`—leaving any `NaN` or `±Inf` entries in
/// the strict upper triangle ($i < j$) completely unread—and sweeps each contiguous lower column
/// (or lower row when `a_sym` is row-major) once in AVX2+FMA registers. When `beta == 0.0`,
/// pre-existing entries in `y` (including `NaN` or `±Inf`) are overwritten without multiplying by
/// `0.0`. Every lower-triangle entry of `a_sym` and every entry of `x` is validated up front so
/// `NaN * 0.0` and `±Inf * 0.0` always fail closed with [`Error::NonFiniteInput`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::compensated_symv_lower_into;
/// use linearspan_core::{Error, MatRef};
///
/// // Symmetric 3x3 matrix with strict-upper NaNs and 1e20 cancellation in row 0.
/// let data = [
///     1e20,     f64::NAN, f64::NAN,
///     1.0,      2.0,      f64::NAN,
///     -1e20,    3.0,      4.0,
/// ];
/// let a_sym = MatRef::from_row_major_slice(&data, 3, 3)?;
/// let mut y = [f64::NAN; 3];
/// compensated_symv_lower_into(0.0, &mut y, 1.0, a_sym, &[1.0, 1.0, 1.0])?;
/// assert_eq!(y, [1.0, 6.0, -1e20 + 7.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a_sym` is not square or `x.len()` / `y.len()` differ
/// from `a_sym.nrows()`, [`Error::InvalidInput`] on logical matrix size overflow,
/// [`Error::NonFiniteInput`] if `beta`, `alpha`, the lower triangle of `a_sym`, `x`, or (when
/// `beta != 0.0`) `y` contains `NaN` or `±Inf`, or [`Error::NumericalInstability`] if an exact
/// output entry overflows `f64::MAX` or underflows a nonzero value to `0.0` (leaving `y`
/// unmodified).
pub fn compensated_symv_lower_into(
    beta: f64,
    y: &mut [f64],
    alpha: f64,
    a_sym: MatRef<'_, f64>,
    x: &[f64],
) -> Result<()> {
    let n = validate_square_mat(a_sym)?;
    if x.len() != n {
        return Err(Error::DimensionMismatch {
            context: "compensated_symv_lower x length".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    if y.len() != n {
        return Err(Error::DimensionMismatch {
            context: "compensated_symv_lower y length".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    crate::blas3::check_factor_size(a_sym)?;
    validate_finite_slice_named("beta", &[beta])?;
    validate_finite_slice_named("alpha", &[alpha])?;

    let ord_a = ordinary_matrix("a_sym", a_sym, true)?;
    let ord_x = ordinary_slice("x", x)?;
    let ord_y = if beta != 0.0 {
        ordinary_slice("y", y)?
    } else {
        true
    };

    if n == 0 {
        return Ok(());
    }
    if alpha == 0.0 {
        if beta == 0.0 {
            y.fill(0.0);
            return Ok(());
        }
        if beta != 1.0 {
            for &yi in y.iter() {
                let z = beta * yi;
                if !z.is_finite() || (yi != 0.0 && z == 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: "compensated SYMV scaled destination outside finite f64 range"
                            .to_owned(),
                    });
                }
            }
            for yi in y.iter_mut() {
                *yi *= beta;
            }
        }
        return Ok(());
    }

    let all_ordinary =
        ordinary(alpha) && ord_a && ord_x && (beta == 0.0 || (ordinary(beta) && ord_y));
    if !all_ordinary {
        for commit in [false, true] {
            for (i, yi) in y.iter_mut().enumerate() {
                let old = if beta == 0.0 { 0.0 } else { *yi };
                let val = eval_sym_row_exact(a_sym, i, alpha, x, beta, old)?;
                if commit {
                    *yi = val;
                }
            }
        }
        return Ok(());
    }

    const COND_POW2: f64 = f64::from_bits((1023 + 44) << 52);
    const COND_GEN: f64 = f64::from_bits((1023 + 42) << 52);
    let alpha_is_pow2 = (alpha.to_bits() & ((1_u64 << 52) - 1)) == 0;
    let cond_scale = if alpha_is_pow2 { COND_POW2 } else { COND_GEN };

    let mut s_buf = [0.0_f64; SYM_EFT_WINDOW];
    let mut c_buf = [0.0_f64; SYM_EFT_WINDOW];
    let mut m_buf = [0.0_f64; SYM_EFT_WINDOW];

    let mut b0 = 0_usize;
    while b0 < n {
        let br = (n - b0).min(SYM_EFT_WINDOW);
        let y_win = &mut y[b0..b0 + br];
        eval_sym_lower_window_eft(
            a_sym,
            alpha,
            x,
            beta,
            y_win,
            b0,
            &mut s_buf[..br],
            &mut c_buf[..br],
            &mut m_buf[..br],
        );
        for r in 0..br {
            let gi = b0 + r;
            let old = if beta == 0.0 { 0.0 } else { y_win[r] };
            y_win[r] = match certify_sym_row(s_buf[r], m_buf[r], n, cond_scale, beta, old) {
                Some(v) => v,
                None => eval_sym_row_exact(a_sym, gi, alpha, x, beta, old)?,
            };
        }
        b0 += br;
    }
    Ok(())
}

/// Internal L1->L2 helper for dense Cholesky iterative refinement (`cholesky/refine.rs`):
/// evaluates compensated residual estimates `r_est[i]` and term-magnitude bounds
/// `mag[i] = |b[i]| + \sum_{j=0}^{n-1} |A_{ij} x_j|` for $r = b - A x$ in a single contiguous
/// lower-triangle pass (`i >= j` only, strict-upper `NaN`-isolated, `0` heap allocations) using
/// caller-provided `n`-element scratch slices `(r_est_out, mag_out, comp_scratch)`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a_sym` is not `n × n` or any slice length differs from
/// `n`. Caller (`refine.rs`) validates ordinary finite lower-triangle inputs up front and applies
/// per-row `((n + 5)^2 * mag[i] <= 2^44 * |r_est[i]|)` certification with `scaled_triple_sum`
/// fallback on uncertified rows.
#[doc(hidden)]
pub fn compensated_sym_lower_residual_eft(
    a_sym: MatRef<'_, f64>,
    b: &[f64],
    x: &[f64],
    r_est_out: &mut [f64],
    mag_out: &mut [f64],
    comp_scratch: &mut [f64],
) -> Result<()> {
    let n = validate_square_mat(a_sym)?;
    for (ctx, actual) in [
        ("sym_lower_residual b length", b.len()),
        ("sym_lower_residual x length", x.len()),
        ("sym_lower_residual r_est_out length", r_est_out.len()),
        ("sym_lower_residual mag_out length", mag_out.len()),
        ("sym_lower_residual comp_scratch length", comp_scratch.len()),
    ] {
        if actual != n {
            return Err(Error::DimensionMismatch {
                context: ctx.to_owned(),
                expected: n,
                actual,
            });
        }
    }
    if n == 0 {
        return Ok(());
    }
    eval_sym_lower_window_eft(a_sym, -1.0, x, 1.0, b, 0, r_est_out, comp_scratch, mag_out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, norm::scale_by_pow2_exp};

    use super::{
        compensated_gemv_into, compensated_gemv_t_into, compensated_sym_lower_residual_eft,
        compensated_symv_lower_into,
    };
    use crate::compensated_dot;

    fn bits_vec(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn issue_20_row_and_beta_y_cancellation_and_super_max_recovery() {
        // 1. Worked case from #20: `[1e20, 1.0, -1e20] · [1.0, 1.0, 1.0] == 1.0` across layouts.
        let a_rm = Mat::from_row_major_slice(
            &[
                1e20, 1.0, -1e20, //
                0.0, 1e20, 3.5, //
            ],
            2,
            3,
        )
        .unwrap();
        let a_cm = Mat::from_fn(2, 3, |i, j| a_rm[(i, j)]);
        for a in [a_rm.as_ref(), a_cm.as_ref()] {
            // Row 0 cancels within `A x`; Row 1 cancels `alpha * (A x)_1` against `beta * y_1`!
            let mut y = [999.0, 1e20];
            compensated_gemv_into(-1.0, &mut y, 1.0, a, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y[0], 1.0 - 999.0);
            assert_eq!(y[1], 3.5);

            // `beta == 0.0` ignores pre-existing `NaN` / `±Inf` in `y`.
            let mut y_dirty = [f64::NAN, f64::INFINITY];
            compensated_gemv_into(0.0, &mut y_dirty, 1.0, a, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y_dirty[0], 1.0);
            assert_eq!(y_dirty[1], 1e20 + 3.5);
        }

        // Transposed `compensated_gemv_t_into` on `A^T` produces bitwise-identical outputs.
        let at_cm = Mat::from_fn(3, 2, |i, j| a_rm[(j, i)]);
        let at_rm = at_cm.to_row_major();
        for at in [at_cm.as_ref(), at_rm.as_ref()] {
            let mut y = [999.0, 1e20];
            compensated_gemv_t_into(-1.0, &mut y, 1.0, at, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y, [1.0 - 999.0, 3.5]);
        }

        // 2. Non-power-of-two `alpha` (`0.3` and `3.0`) + `Dot2` low-limb product recovery:
        // `3.0 * ((1 + 2^-27)^2 - (1 + 2^-26)) == 3.0 * 2^-54`.
        let d = scale_by_pow2_exp(1.0, -27);
        let two_d = scale_by_pow2_exp(1.0, -26);
        let a_low = Mat::from_row_major_slice(&[1.0 + d, -1.0, -two_d], 1, 3).unwrap();
        let mut y_low = [0.0];
        compensated_gemv_into(0.0, &mut y_low, 3.0, a_low.as_ref(), &[1.0 + d, 1.0, 1.0]).unwrap();
        assert_eq!(y_low[0], 3.0 * scale_by_pow2_exp(1.0, -54));

        // 3. Super-`f64::MAX` cancelling overflow (`2 * MAX + 7.0 - 2 * MAX == 7.0`) and
        // `alpha * (A x) + beta * y` super-`MAX` cancellation (`2 * MAX - 2 * MAX + 5 == 5`).
        let a_max = Mat::from_row_major_slice(
            &[
                f64::MAX,
                3.5,
                -f64::MAX, //
                f64::MAX,
                2.5,
                0.0,
            ],
            2,
            3,
        )
        .unwrap();
        let mut y_max = [0.0, f64::MAX];
        compensated_gemv_into(-2.0, &mut y_max, 2.0, a_max.as_ref(), &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(y_max, [7.0, 5.0]);

        // 4. Intermediate `A * x` underflow rescued by large `alpha` (`2^1000 * 2^-550 * 2^-549
        // + 2^1000 * 2^-1000 * 2^-99 == 2^-98`, where naive `A * x` flushes both terms to `0.0`).
        let a_tiny = Mat::from_row_major_slice(
            &[scale_by_pow2_exp(1.0, -550), scale_by_pow2_exp(1.0, -1000)],
            1,
            2,
        )
        .unwrap();
        let x_tiny = [scale_by_pow2_exp(1.0, -549), scale_by_pow2_exp(1.0, -99)];
        let mut y_tiny = [0.0];
        compensated_gemv_into(
            0.0,
            &mut y_tiny,
            scale_by_pow2_exp(1.0, 1000),
            a_tiny.as_ref(),
            &x_tiny,
        )
        .unwrap();
        assert_eq!(y_tiny[0], scale_by_pow2_exp(1.0, -98));
    }

    #[test]
    fn bitwise_layout_parity_with_compensated_dot_and_empty_shapes() {
        for (m, n) in [
            (0_usize, 0_usize),
            (0, 4),
            (3, 0),
            (1, 1),
            (7, 19),
            (13, 33),
        ] {
            let a_cm = Mat::from_fn(m, n, |i, j| {
                (((i * 7 + j * 11 + 3) as f64) * 0.47).sin() * 10.0 - 0.125 * (j as f64)
            });
            let a_rm = a_cm.to_row_major();
            let mut pad_buf = vec![f64::NAN; (2 * m + 3) * (2 * n + 3)];
            for j in 0..n {
                for i in 0..m {
                    pad_buf[(1 + 2 * i) * (2 * n + 3) + (1 + 2 * j)] = a_cm[(i, j)];
                }
            }
            let a_st =
                MatRef::from_strided_slice(&pad_buf[(2 * n + 4)..], m, n, 2 * (2 * n + 3), 2)
                    .unwrap();

            let x: Vec<f64> = (0..n).map(|j| ((j * 5 + 1) as f64 * 0.31).cos()).collect();
            let xt: Vec<f64> = (0..m).map(|i| ((i * 3 + 2) as f64 * 0.59).sin()).collect();

            // At `alpha = 1.0, beta = 0.0`, every row matches `compensated_dot` bit-for-bit!
            let mut y_cm = vec![-1.0_f64; m];
            let mut y_rm = vec![-1.0_f64; m];
            let mut y_st = vec![-1.0_f64; m];
            compensated_gemv_into(0.0, &mut y_cm, 1.0, a_cm.as_ref(), &x).unwrap();
            compensated_gemv_into(0.0, &mut y_rm, 1.0, a_rm.as_ref(), &x).unwrap();
            compensated_gemv_into(0.0, &mut y_st, 1.0, a_st, &x).unwrap();
            assert_eq!(bits_vec(&y_cm), bits_vec(&y_rm));
            assert_eq!(bits_vec(&y_cm), bits_vec(&y_st));

            for (i, &got) in y_cm.iter().enumerate() {
                let row: Vec<f64> = (0..n).map(|j| a_cm[(i, j)]).collect();
                let want = compensated_dot(&row, &x).unwrap();
                assert_eq!(got.to_bits(), want.to_bits());
            }

            // Transposed parity across layouts.
            let mut yt_cm = vec![2.5_f64; n];
            let mut yt_rm = vec![2.5_f64; n];
            let mut yt_st = vec![2.5_f64; n];
            compensated_gemv_t_into(-0.75, &mut yt_cm, 1.3, a_cm.as_ref(), &xt).unwrap();
            compensated_gemv_t_into(-0.75, &mut yt_rm, 1.3, a_rm.as_ref(), &xt).unwrap();
            compensated_gemv_t_into(-0.75, &mut yt_st, 1.3, a_st, &xt).unwrap();
            assert_eq!(bits_vec(&yt_cm), bits_vec(&yt_rm));
            assert_eq!(bits_vec(&yt_cm), bits_vec(&yt_st));
        }
    }

    #[test]
    fn fail_closed_nan_times_zero_dimensions_and_atomic_overflow_underflow() {
        let mut y = [12.0, -34.0];
        let y_before = bits_vec(&y);

        // `NaN * 0.0` in `a` or `x` MUST fail closed with `NonFiniteInput` (unlike uncompensated
        // `gemv_into`), reporting canonical column-major index on `a` for both normal & transposed!
        let mut a_nan = Mat::from_row_major_slice(&[1.0, 2.0, f64::NAN, 4.0], 2, 2).unwrap();
        // `(1, 0)` has canonical column-major index `0 * 2 + 1 = 1`.
        assert_eq!(
            compensated_gemv_into(1.0, &mut y, 1.0, a_nan.as_ref(), &[0.0, 1.0]),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            compensated_gemv_t_into(1.0, &mut y, 1.0, a_nan.as_ref(), &[1.0, 0.0]),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        assert_eq!(bits_vec(&y), y_before);

        a_nan[(1, 0)] = 0.0;
        assert_eq!(
            compensated_gemv_into(1.0, &mut y, 1.0, a_nan.as_ref(), &[f64::NAN, 1.0]),
            Err(Error::NonFiniteInput {
                name: "x".to_owned(),
                index: 0,
            })
        );
        assert_eq!(bits_vec(&y), y_before);

        // Non-finite `y` rejected when `beta != 0.0`, ignored when `beta == 0.0`.
        let clean = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let mut y_nan = [1.0, f64::NAN];
        assert_eq!(
            compensated_gemv_into(1.0, &mut y_nan, 1.0, clean.as_ref(), &[1.0, 1.0]),
            Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 1,
            })
        );

        // Late-row overflow (`row 0` fits, `row 1` overflows `MAX * 2`) preserves `y` atomically!
        let a_ovf = Mat::from_row_major_slice(&[1.0, 2.0, f64::MAX, 0.0], 2, 2).unwrap();
        assert!(matches!(
            compensated_gemv_into(1.0, &mut y, 1.0, a_ovf.as_ref(), &[2.0, 1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&y), y_before);

        // Late-row nonzero subnormal underflow (`row 0` fits, `row 1` has `2^-1074 * 0.5 -> 0`)
        // preserves `y` atomically!
        let u = f64::from_bits(1);
        let a_udf = Mat::from_row_major_slice(&[1.0, 2.0, u, 0.0], 2, 2).unwrap();
        assert!(matches!(
            compensated_gemv_into(0.0, &mut y, 1.0, a_udf.as_ref(), &[0.5, 0.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&y), y_before);

        // Dimension mismatches leave `y` untouched.
        assert!(matches!(
            compensated_gemv_into(1.0, &mut y, 1.0, clean.as_ref(), &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            compensated_gemv_t_into(1.0, &mut y, 1.0, clean.as_ref(), &[1.0, 2.0, 3.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(bits_vec(&y), y_before);
    }

    #[test]
    fn symmetric_lower_eft_recovers_cross_triangle_cancellation_and_isolates_upper_nan() {
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x777);
        // Row 1 cancels lower AXPY `a[1, 0] * x[0] = -1e20` against mirrored upper Dot2
        // `a[2, 1] * x[2] + a[3, 1] * x[3] = 1e20 + 1.0` without losing `1.0` during merge!
        let mut sym_cm = Mat::from_fn(4, 4, |_, _| sentinel);
        sym_cm[(0, 0)] = 2.0;
        sym_cm[(1, 0)] = -1e20;
        sym_cm[(2, 0)] = 0.5;
        sym_cm[(3, 0)] = -0.5;
        sym_cm[(1, 1)] = 0.0;
        sym_cm[(2, 1)] = 1e20;
        sym_cm[(3, 1)] = 1.0;
        sym_cm[(2, 2)] = 3.0;
        sym_cm[(3, 2)] = -2.0;
        sym_cm[(3, 3)] = 5.0;

        let sym_rm = sym_cm.to_row_major();
        let mut pad = vec![sentinel; 9 * 11];
        for j in 0..4 {
            for i in j..4 {
                pad[(2 * j + 1) * 11 + (2 * i + 1)] = sym_cm[(i, j)];
            }
        }
        let sym_st = MatRef::from_strided_slice(&pad[12..], 4, 4, 2, 22).unwrap();

        let x = [1.0, 1.0, 1.0, 1.0];
        // Exact symmetric A * x:
        // row 0: 2 - 1e20 + 0.5 - 0.5 = 2 - 1e20
        // row 1: -1e20 + 0 + 1e20 + 1 = 1.0
        // row 2: 0.5 + 1e20 + 3 - 2 = 1e20 + 1.5
        // row 3: -0.5 + 1 - 2 + 5 = 3.5
        for view in [sym_cm.as_ref(), sym_rm.as_ref(), sym_st] {
            let mut y = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, sentinel];
            compensated_symv_lower_into(0.0, &mut y, 1.0, view, &x).unwrap();
            assert_eq!(y[1], 1.0);
            assert_eq!(y[3], 3.5);

            // Now cancel row 0 and row 2 against `beta * y`!
            let mut y_cancel = [-1e20, 10.0, 1e20, 3.5];
            compensated_symv_lower_into(-1.0, &mut y_cancel, 1.0, view, &x).unwrap();
            assert_eq!(y_cancel, [2.0, -9.0, 1.5, 0.0]);

            // Residual helper `r = b - A x` preserves strict-upper NaN isolation and exact Dot2 cancellation.
            let b = [2.0 - 1e20, 1.25, 1e20 + 1.5, 4.0];
            let mut r_est = [0.0; 4];
            let mut mag = [0.0; 4];
            let mut comp = [0.0; 4];
            compensated_sym_lower_residual_eft(view, &b, &x, &mut r_est, &mut mag, &mut comp)
                .unwrap();
            assert_eq!(r_est[1], 0.25);
            assert_eq!(r_est[3], 0.5);
            assert!(mag[1] >= 2e20);
        }
    }

    #[test]
    fn symmetric_lower_eft_multi_window_matches_single_pass_to_zero_ulp_and_fails_closed() {
        // Choose `n` exceeding `SYM_EFT_WINDOW` under Miri (`32` -> `n = 41`) and covering unaligned
        // 4-lane tails (`69`) in regular tests; also compare directly against single-window residual EFT!
        let sizes: &[usize] = if cfg!(miri) {
            &[1, 7, 41]
        } else {
            &[1, 17, 69, 533]
        };
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0xabc);

        for &n in sizes {
            let full_sym = Mat::from_fn(n, n, |i, j| {
                let (lo, hi) = (i.min(j), i.max(j));
                (((lo * 13 + hi * 7 + 5) as f64) * 0.37).sin() * 4.0
                    + if i == j { 10.0 } else { 0.0 }
            });
            let mut lower_cm = full_sym.clone();
            for j in 0..n {
                for i in 0..j {
                    lower_cm[(i, j)] = sentinel;
                }
            }
            let lower_rm = lower_cm.to_row_major();
            let x: Vec<f64> = (0..n).map(|i| ((i * 5 + 1) as f64 * 0.23).cos()).collect();
            let b: Vec<f64> = (0..n).map(|i| ((i * 9 + 2) as f64 * 0.19).sin()).collect();

            // `compensated_symv_lower_into` on `n > SYM_EFT_WINDOW` (windowed) with `alpha = -1, beta = 1`
            // must match single-window `compensated_sym_lower_residual_eft` to `0` ULPs on ordinary inputs!
            for lower in [lower_cm.as_ref(), lower_rm.as_ref()] {
                let mut y_symv = b.clone();
                compensated_symv_lower_into(1.0, &mut y_symv, -1.0, lower, &x).unwrap();

                let mut r_est = vec![0.0; n];
                let mut mag = vec![0.0; n];
                let mut comp = vec![0.0; n];
                compensated_sym_lower_residual_eft(lower, &b, &x, &mut r_est, &mut mag, &mut comp)
                    .unwrap();
                assert_eq!(bits_vec(&y_symv), bits_vec(&r_est), "n={n}");

                let mut y_gemv = b.clone();
                compensated_gemv_into(1.0, &mut y_gemv, -1.0, full_sym.as_ref(), &x).unwrap();
                for i in 0..n {
                    assert!(
                        (y_symv[i] - y_gemv[i]).abs() <= 1e-13 * y_gemv[i].abs().max(1.0),
                        "n={n}, row={i}"
                    );
                }
            }
        }

        // Fail-closed checks: `NaN * 0.0` in lower triangle reports canonical col-major index;
        // super-MAX cancellation succeeds; late-row overflow leaves `y` untouched.
        let mut a_bad = Mat::from_row_major_slice(&[1.0, sentinel, 2.0, 3.0], 2, 2).unwrap();
        a_bad[(1, 0)] = f64::NEG_INFINITY; // canonical col-major index 1
        let mut y = [5.0, -7.0];
        assert_eq!(
            compensated_symv_lower_into(1.0, &mut y, 1.0, a_bad.as_ref(), &[0.0, 0.0]),
            Err(Error::NonFiniteInput {
                name: "a_sym".to_owned(),
                index: 1,
            })
        );
        assert_eq!(y, [5.0, -7.0]);

        let a_max = Mat::from_row_major_slice(&[f64::MAX, sentinel, -f64::MAX, 3.0], 2, 2).unwrap();
        let mut y_max = [2.5, f64::MAX];
        compensated_symv_lower_into(2.0, &mut y_max, 2.0, a_max.as_ref(), &[1.0, 1.0]).unwrap();
        assert_eq!(y_max, [5.0, 6.0]);

        let a_ovf = Mat::from_row_major_slice(&[1.0, sentinel, 0.0, f64::MAX], 2, 2).unwrap();
        let mut y_ovf = [9.0, -4.0];
        assert!(matches!(
            compensated_symv_lower_into(0.0, &mut y_ovf, 2.0, a_ovf.as_ref(), &[1.0, 1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(y_ovf, [9.0, -4.0]);
    }
}
