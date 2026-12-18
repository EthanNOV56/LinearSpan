//! Demmel–Kahan zero-shift and Golub–Kahan Wilkinson-shift implicit bidiagonal SVD solver
//! (`LAPACK dbdsqr` + `dlasv2` equivalent).
//!
//! Exposed as [`bidiag_svd_qr`] so Wave 3 Divide-and-Conquer Bidiagonal SVD (`min(m, n) >= 128`)
//! can dispatch leaf subproblems and run in-repo differential oracle checks directly against this
//! high-relative-accuracy QR solver.

use linearspan_blas::{apply_givens_cols, apply_givens_rows, givens_rotation};
use linearspan_core::{Error, MatMut, Result, l2_norm, validate_finite_slice_named};

use crate::{centered_spectrum_shift, ilog2_floor_pos, scale_by_pow2_exp};

/// Maximum full sweeps per singular value before failing closed with [`Error::ConvergenceFailure`].
const MAX_SWEEPS_PER_SV: usize = 60;

/// Closed-form $2 \times 2$ upper-bidiagonal SVD output (`LAPACK dlasv2`).
#[derive(Debug, Clone, Copy)]
struct Svd2x2 {
    /// Signed top-left diagonal entry after orthogonal equivalence (`|s0| == ssmax`).
    s0: f64,
    /// Signed bottom-right diagonal entry after orthogonal equivalence (`|s1| == ssmin`).
    s1: f64,
    /// Smallest singular value (`>= 0.0`).
    ssmin: f64,
    csl: f64,
    snl: f64,
    csr: f64,
    snr: f64,
}

/// Exact closed-form SVD of a $2 \times 2$ upper-triangular matrix
/// $B_2 = \begin{bmatrix} f & g \\ 0 & h \end{bmatrix}$ (`LAPACK dlasv2`, Demmel & Kahan 1990),
/// preserving high relative accuracy on both $\sigma_{\max}$ and $\sigma_{\min}$ across extreme
/// ratios (e.g. `f = 1.0, g = 1e-12, h = 1e-24`).
///
/// Satisfies:
/// $$\begin{bmatrix} csl & snl \\ -snl & csl \end{bmatrix}
/// \begin{bmatrix} f & g \\ 0 & h \end{bmatrix}
/// \begin{bmatrix} csr & -snr \\ snr & csr \end{bmatrix}
/// = \begin{bmatrix} s_0 & 0 \\ 0 & s_1 \end{bmatrix},$$
/// with $|s_0| = \sigma_{\max} \ge |s_1| = \sigma_{\min} \ge 0$.
#[must_use]
fn svd_2x2_upper(f: f64, g: f64, h: f64) -> Svd2x2 {
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = ht.abs();
    let gt = g;
    let ga = gt.abs();

    // Determine dominant entry index `pmax` (`1` = f, `2` = g, `3` = h) for exact sign recovery.
    let mut pmax = 1_u8;
    let swap = fa < ha;
    if swap {
        pmax = 3;
        core::mem::swap(&mut ft, &mut ht);
        core::mem::swap(&mut fa, &mut ha);
    }

    if ga == 0.0 {
        let (csl, snl, csr, snr, s0, s1) = if swap {
            (0.0, 1.0, 0.0, 1.0, h, f)
        } else {
            (1.0, 0.0, 1.0, 0.0, f, h)
        };
        return Svd2x2 {
            s0,
            s1,
            ssmin: ha,
            csl,
            snl,
            csr,
            snr,
        };
    }

    if ga > fa {
        pmax = 2;
    }

    let d = fa - ha;
    let l = if fa == 0.0 {
        0.0
    } else if d == fa {
        1.0
    } else {
        d / fa
    };
    let t = 2.0 - l;

    let (ssmin, ssmax, clt, slt, crt, srt) = if ga < fa {
        // `ga < fa` (note `fa > 0` strictly).
        let m = gt / ft;
        let s = l2_norm(&[t, m]);
        let r = if l == 0.0 { m.abs() } else { l2_norm(&[l, m]) };
        let a = 0.5 * (s + r);
        let ssmin = ha / a;
        let ssmax = fa * a;

        let t_val = if m == 0.0 {
            if l == 0.0 {
                2.0_f64.copysign(ft) * gt.signum()
            } else {
                gt / d.copysign(ft) + m / t
            }
        } else {
            (m / (s + t) + m / (r + l)) * (1.0 + a)
        };
        let l_hyp = l2_norm(&[t_val, 2.0]);
        let crt = 2.0 / l_hyp;
        let srt = t_val / l_hyp;
        let clt = (crt + srt * m) / a;
        let slt = (ht / ft) * srt / a;
        (ssmin, ssmax, clt, slt, crt, srt)
    } else if fa == 0.0 {
        // `fa == 0` => `ha == 0` (`f == 0 && h == 0`, pure off-diagonal `[[0, g], [0, 0]]`).
        let ssmin = 0.0;
        let ssmax = ga;
        let clt = 1.0;
        let slt = 0.0;
        let crt = 0.0;
        let srt = gt.signum();
        (ssmin, ssmax, clt, slt, crt, srt)
    } else {
        // `ga >= fa > 0`: normalize by `1 / m = ft / gt` (`inv_ma = fa / ga in (0, 1]`).
        let inv_m = ft / gt;
        let inv_ma = fa / ga;
        let s_bar = l2_norm(&[1.0, t * inv_ma]);
        let r_bar = if l == 0.0 {
            1.0
        } else {
            l2_norm(&[1.0, l * inv_ma])
        };
        let a_bar = 0.5 * (s_bar + r_bar);
        let ssmin = (ha / a_bar) * inv_ma;
        let ssmax = ga * a_bar;

        let t_bar = (1.0 / (s_bar + t * inv_ma) + 1.0 / (r_bar + l * inv_ma)) * (inv_ma + a_bar);
        let two_na = 2.0 * inv_ma;
        let hyp = l2_norm(&[two_na, t_bar]);
        let crt = two_na / hyp;
        let srt = t_bar.copysign(inv_m) / hyp;
        let sgn_m = inv_m.signum();
        let clt = (crt * inv_ma + srt * sgn_m) / a_bar;
        let slt = ((ht / gt) * sgn_m) * srt / a_bar;
        (ssmin, ssmax, clt, slt, crt, srt)
    };

    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };

    // Recover exact signed `s0` (`|s0| = ssmax`) and `s1` (`|s1| = ssmin`) without underflow.
    let sign_nz = |x: f64| -> f64 { if x >= 0.0 { 1.0 } else { -1.0 } };
    let tsign = match pmax {
        1 => sign_nz(csr) * sign_nz(csl) * sign_nz(f),
        2 => sign_nz(snr) * sign_nz(csl) * sign_nz(g),
        _ => sign_nz(snr) * sign_nz(snl) * sign_nz(h),
    };
    let s0 = ssmax.copysign(tsign);
    let s1 = ssmin.copysign(sign_nz(f) * sign_nz(h) * tsign);

    Svd2x2 {
        s0,
        s1,
        ssmin,
        csl,
        snl,
        csr,
        snr,
    }
}

/// Decouple a zero diagonal entry `d[zero_idx] == 0.0` (`lo <= zero_idx < hi`) by chasing
/// `e[zero_idx]` across row `zero_idx` via left Givens rotations.
fn decouple_zero_diag_row(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    zero_idx: usize,
    hi: usize,
    want_u: bool,
) -> Result<()> {
    let mut bulge = e[zero_idx];
    e[zero_idx] = 0.0;
    for k in (zero_idx + 1)..=hi {
        if bulge == 0.0 {
            break;
        }
        let (c, s, r) = givens_rotation(d[k], bulge);
        d[k] = r;
        if k < hi {
            bulge = -s * e[k];
            e[k] *= c;
        }
        if want_u {
            apply_givens_cols(u.reborrow_mut(), zero_idx, k, c, -s)?;
        }
    }
    Ok(())
}

/// Decouple a zero trailing diagonal entry `d[hi] == 0.0` by chasing `e[hi - 1]` up column `hi`
/// via right Givens rotations.
fn decouple_zero_diag_last_col(
    d: &mut [f64],
    e: &mut [f64],
    mut vt: MatMut<'_, f64>,
    lo: usize,
    hi: usize,
    want_vt: bool,
) -> Result<()> {
    let mut bulge = e[hi - 1];
    e[hi - 1] = 0.0;
    for k in (lo..hi).rev() {
        if bulge == 0.0 {
            break;
        }
        let (c, s, r) = givens_rotation(d[k], bulge);
        d[k] = r;
        if k > lo {
            bulge = -s * e[k - 1];
            e[k - 1] *= c;
        }
        if want_vt {
            apply_givens_rows(vt.reborrow_mut(), k, hi, c, s)?;
        }
    }
    Ok(())
}

/// Demmel–Kahan implicit zero-shift QR sweep (`lo -> hi`, pure products + Givens rotations, zero
/// additions/subtractions on `d` or `e`).
fn zero_shift_sweep_forward(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
    lo: usize,
    hi: usize,
) -> Result<()> {
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;
    let mut cs = 1.0_f64;
    let mut oldcs = 1.0_f64;
    let mut oldsn = 0.0_f64;

    for i in lo..hi {
        let (c_r, s_r, r) = givens_rotation(d[i] * cs, e[i]);
        cs = c_r;
        if i > lo {
            e[i - 1] = oldsn * r;
        }
        let (c_l, s_l, d_new) = givens_rotation(oldcs * r, d[i + 1] * s_r);
        oldcs = c_l;
        oldsn = s_l;
        d[i] = d_new;

        if want_vt {
            apply_givens_rows(vt.reborrow_mut(), i, i + 1, c_r, s_r)?;
        }
        if want_u {
            apply_givens_cols(u.reborrow_mut(), i, i + 1, c_l, s_l)?;
        }
    }

    let h = d[hi] * cs;
    e[hi - 1] = h * oldsn;
    d[hi] = h * oldcs;
    Ok(())
}

/// Demmel–Kahan implicit zero-shift QL sweep (`hi -> lo`, pure products + Givens rotations).
fn zero_shift_sweep_backward(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
    lo: usize,
    hi: usize,
) -> Result<()> {
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;
    let mut cs = 1.0_f64;
    let mut oldcs = 1.0_f64;
    let mut oldsn = 0.0_f64;

    for i in ((lo + 1)..=hi).rev() {
        let (c_l, s_l, r) = givens_rotation(d[i] * cs, e[i - 1]);
        cs = c_l;
        if i < hi {
            e[i] = oldsn * r;
        }
        let (c_r, s_r, d_new) = givens_rotation(oldcs * r, d[i - 1] * s_l);
        oldcs = c_r;
        oldsn = s_r;
        d[i] = d_new;

        if want_u {
            apply_givens_cols(u.reborrow_mut(), i - 1, i, c_l, -s_l)?;
        }
        if want_vt {
            apply_givens_rows(vt.reborrow_mut(), i - 1, i, c_r, -s_r)?;
        }
    }

    let h = d[lo] * cs;
    d[lo] = h * oldcs;
    e[lo] = h * oldsn;
    Ok(())
}

/// Standard Golub–Kahan shifted implicit QR sweep (`lo -> hi`, `shift > 0`).
fn shifted_sweep_forward(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
    lo: usize,
    hi: usize,
    shift: f64,
) -> Result<()> {
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;
    let d_lo = d[lo];
    let mut f = (d_lo.abs() - shift) * (1.0_f64.copysign(d_lo) + shift / d_lo);
    let mut g = e[lo];

    for i in lo..hi {
        let (c_r, s_r, r_r) = givens_rotation(f, g);
        if i > lo {
            e[i - 1] = r_r;
        }
        let di = d[i];
        let ei = e[i];
        f = c_r.mul_add(di, s_r * ei);
        e[i] = c_r.mul_add(ei, -s_r * di);
        g = s_r * d[i + 1];
        d[i + 1] *= c_r;

        if want_vt {
            apply_givens_rows(vt.reborrow_mut(), i, i + 1, c_r, s_r)?;
        }

        let (c_l, s_l, r_l) = givens_rotation(f, g);
        d[i] = r_l;
        let ei_cur = e[i];
        let di1 = d[i + 1];
        f = c_l.mul_add(ei_cur, s_l * di1);
        d[i + 1] = c_l.mul_add(di1, -s_l * ei_cur);
        if i + 1 < hi {
            g = s_l * e[i + 1];
            e[i + 1] *= c_l;
        }

        if want_u {
            apply_givens_cols(u.reborrow_mut(), i, i + 1, c_l, s_l)?;
        }
    }

    e[hi - 1] = f;
    Ok(())
}

/// Standard Golub–Kahan shifted implicit QL sweep (`hi -> lo`, `shift > 0`).
fn shifted_sweep_backward(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
    lo: usize,
    hi: usize,
    shift: f64,
) -> Result<()> {
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;
    let d_hi = d[hi];
    let mut f = (d_hi.abs() - shift) * (1.0_f64.copysign(d_hi) + shift / d_hi);
    let mut g = e[hi - 1];

    for i in ((lo + 1)..=hi).rev() {
        let (c_l, s_l, r_l) = givens_rotation(f, g);
        if i < hi {
            e[i] = r_l;
        }
        let di = d[i];
        let ei1 = e[i - 1];
        f = c_l.mul_add(di, s_l * ei1);
        e[i - 1] = c_l.mul_add(ei1, -s_l * di);
        g = s_l * d[i - 1];
        d[i - 1] *= c_l;

        if want_u {
            apply_givens_cols(u.reborrow_mut(), i - 1, i, c_l, -s_l)?;
        }

        let (c_r, s_r, r_r) = givens_rotation(f, g);
        d[i] = r_r;
        let ei1_cur = e[i - 1];
        let di1 = d[i - 1];
        f = c_r.mul_add(ei1_cur, s_r * di1);
        d[i - 1] = c_r.mul_add(di1, -s_r * ei1_cur);
        if i - 1 > lo {
            g = s_r * e[i - 2];
            e[i - 2] *= c_r;
        }

        if want_vt {
            apply_givens_rows(vt.reborrow_mut(), i - 1, i, c_r, -s_r)?;
        }
    }

    e[lo] = f;
    Ok(())
}

/// Negate column `col` of `u` in place (`u.nrows() > 0`).
#[inline]
fn negate_col(mut u: MatMut<'_, f64>, col: usize) {
    for r in 0..u.nrows() {
        let v = -u[(r, col)];
        u[(r, col)] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Negate row `row` of `vt` in place (`vt.ncols() > 0`), used only when `u` is unaccumulated (`0 x 0`).
#[inline]
fn negate_row(mut vt: MatMut<'_, f64>, row: usize) {
    for c in 0..vt.ncols() {
        let v = -vt[(row, c)];
        vt[(row, c)] = if v == 0.0 { 0.0 } else { v };
    }
}

/// Compute all singular values and (optionally) accumulated left/right singular vectors of an
/// upper bidiagonal matrix $B \in \mathbb{R}^{k \times k}$ (`d` of length `k`, superdiagonal `e`
/// of length `k - 1`) via Demmel–Kahan zero-shift and Wilkinson-shift implicit QR/QL iteration
/// (`LAPACK dbdsqr`-equivalent).
///
/// - Preserves the invariant $U \cdot \operatorname{bidiag}(d, e) \cdot V_T = \text{const}$:
///   when `u` is non-empty, requires `u.ncols() == k` and right-multiplies `u` ($U \leftarrow U U_B$);
///   when `vt` is non-empty, requires `vt.nrows() == k` and left-multiplies `vt` ($V_T \leftarrow V_B^\top V_T$).
///   Pass `0 x 0` views for `u` and/or `vt` when singular vectors are not required.
/// - On return, `d` contains non-negative singular values sorted in **non-increasing (descending)**
///   order ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$), `e` is zeroed, any negative
///   diagonal signs have been absorbed into `u` (or `vt` if `u` is empty), and columns of `u` /
///   rows of `vt` are permuted in lockstep.
/// - Performs strictly `0` heap allocations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible lengths/dimensions,
/// [`Error::NonFiniteInput`] if `d` or `e` contains non-finite entries,
/// [`Error::NumericalInstability`] if block unscaling overflows `f64::MAX`, or
/// [`Error::ConvergenceFailure`] if iteration fails to converge within the sweep budget.
pub(crate) fn bidiag_svd_qr(
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut vt: MatMut<'_, f64>,
) -> Result<()> {
    let k = d.len();
    let want_u = u.nrows() > 0 || u.ncols() > 0;
    let want_vt = vt.nrows() > 0 || vt.ncols() > 0;

    if k == 0 {
        if !e.is_empty() {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_qr superdiagonal length".to_owned(),
                expected: 0,
                actual: e.len(),
            });
        }
        if want_u {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_qr u.ncols".to_owned(),
                expected: 0,
                actual: u.ncols(),
            });
        }
        if want_vt {
            return Err(Error::DimensionMismatch {
                context: "bidiag_svd_qr vt.nrows".to_owned(),
                expected: 0,
                actual: vt.nrows(),
            });
        }
        return Ok(());
    }

    if e.len() != k - 1 {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_qr superdiagonal length".to_owned(),
            expected: k - 1,
            actual: e.len(),
        });
    }
    if want_u && u.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_qr u.ncols".to_owned(),
            expected: k,
            actual: u.ncols(),
        });
    }
    if want_vt && vt.nrows() != k {
        return Err(Error::DimensionMismatch {
            context: "bidiag_svd_qr vt.nrows".to_owned(),
            expected: k,
            actual: vt.nrows(),
        });
    }

    validate_finite_slice_named("d", d)?;
    validate_finite_slice_named("e", e)?;

    if k == 1 {
        if d[0] < 0.0 {
            d[0] = -d[0];
            if want_u {
                negate_col(u.reborrow_mut(), 0);
            } else if want_vt {
                negate_row(vt.reborrow_mut(), 0);
            }
        } else if d[0] == 0.0 {
            d[0] = 0.0;
        }
        return Ok(());
    }

    let max_sweeps = MAX_SWEEPS_PER_SV.saturating_mul(k).max(120);
    let mut sweeps = 0_usize;

    let mut hi_outer = k - 1;
    while hi_outer > 0 {
        // Peel off already-converged trailing superdiagonal entries.
        if e[hi_outer - 1] == 0.0 {
            hi_outer -= 1;
            continue;
        }

        // Find the minimal `lo_blk` such that `lo_blk..=hi_outer` has no exact zero in `e`.
        let mut lo_blk = hi_outer;
        while lo_blk > 0 && e[lo_blk - 1] != 0.0 {
            lo_blk -= 1;
        }

        // Local exact power-of-two equilibration of active unreduced block `lo_blk..=hi_outer`.
        let mut bnorm = 0.0_f64;
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for &dv in &d[lo_blk..=hi_outer] {
            let av = dv.abs();
            if av > 0.0 {
                bnorm = bnorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        for &ev in &e[lo_blk..hi_outer] {
            let av = ev.abs();
            if av > 0.0 {
                bnorm = bnorm.max(av);
                let ex = ilog2_floor_pos(av);
                min_exp = min_exp.min(ex);
                max_exp = max_exp.max(ex);
            }
        }
        if bnorm == 0.0 {
            for ev in &mut e[lo_blk..hi_outer] {
                *ev = 0.0;
            }
            hi_outer = lo_blk;
            continue;
        }

        let blk_shift = centered_spectrum_shift(min_exp, max_exp);
        if blk_shift != 0 {
            for dv in &mut d[lo_blk..=hi_outer] {
                *dv = scale_by_pow2_exp(*dv, blk_shift);
            }
            for ev in &mut e[lo_blk..hi_outer] {
                *ev = scale_by_pow2_exp(*ev, blk_shift);
            }
        }

        // Converge all superdiagonals inside `lo_blk..=hi_outer` before unscaling this block.
        let mut cur_hi = hi_outer;
        let mut locked_bounds: Option<(usize, usize, bool)> = None;
        while cur_hi > lo_blk {
            if e[cur_hi - 1] == 0.0 {
                cur_hi -= 1;
                continue;
            }

            let mut cur_lo = cur_hi;
            while cur_lo > lo_blk && e[cur_lo - 1] != 0.0 {
                cur_lo -= 1;
            }

            // Step A: Exact zero-diagonal decoupling inside `cur_lo..=cur_hi`.
            if d[cur_hi] == 0.0 {
                decouple_zero_diag_last_col(d, e, vt.reborrow_mut(), cur_lo, cur_hi, want_vt)?;
                cur_hi -= 1;
                locked_bounds = None;
                continue;
            }
            let mut zero_row_opt = None;
            for (idx, &dv) in d.iter().enumerate().take(cur_hi).skip(cur_lo) {
                if dv == 0.0 {
                    zero_row_opt = Some(idx);
                    break;
                }
            }
            if let Some(z_idx) = zero_row_opt {
                decouple_zero_diag_row(d, e, u.reborrow_mut(), z_idx, cur_hi, want_u)?;
                locked_bounds = None;
                continue;
            }

            // Step B: Closed-form 2x2 SVD (`dlasv2`) whenever `cur_hi == cur_lo + 1`.
            if cur_hi == cur_lo + 1 {
                let svd2 = svd_2x2_upper(d[cur_lo], e[cur_lo], d[cur_hi]);
                d[cur_lo] = svd2.s0;
                d[cur_hi] = svd2.s1;
                e[cur_lo] = 0.0;
                if want_u {
                    apply_givens_cols(u.reborrow_mut(), cur_lo, cur_hi, svd2.csl, svd2.snl)?;
                }
                if want_vt {
                    apply_givens_rows(vt.reborrow_mut(), cur_lo, cur_hi, svd2.csr, svd2.snr)?;
                }
                cur_hi -= 1;
                locked_bounds = None;
                continue;
            }

            // Step C: Demmel–Kahan O(1)-space forward & backward relative deflation checks and
            // `sminoa` lower-bound estimation across `cur_lo..=cur_hi`.
            let mut smax = d[cur_hi].abs();
            for j in cur_lo..cur_hi {
                smax = smax.max(d[j].abs()).max(e[j].abs());
            }

            let mut deflated_any = false;
            let mut mu = d[cur_lo].abs();
            let mut sminoa = mu;
            for j in cur_lo..cur_hi {
                let aej = e[j].abs();
                if aej <= (8.0 * f64::EPSILON * mu).max(f64::from_bits(1)) {
                    e[j] = 0.0;
                    deflated_any = true;
                    break;
                }
                mu = d[j + 1].abs() * (mu / (mu + aej));
                sminoa = sminoa.min(mu);
            }
            if deflated_any {
                locked_bounds = None;
                continue;
            }

            let mut lam = d[cur_hi].abs();
            sminoa = sminoa.min(lam);
            for j in (cur_lo..cur_hi).rev() {
                let aej = e[j].abs();
                if aej <= (8.0 * f64::EPSILON * lam).max(f64::from_bits(1)) {
                    e[j] = 0.0;
                    deflated_any = true;
                    break;
                }
                lam = d[j].abs() * (lam / (lam + aej));
                sminoa = sminoa.min(lam);
            }
            if deflated_any {
                locked_bounds = None;
                continue;
            }

            if sweeps >= max_sweeps {
                let max_e = e[cur_lo..cur_hi]
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                return Err(Error::ConvergenceFailure {
                    algorithm: "bidiag_svd_qr".to_owned(),
                    iterations: sweeps,
                    detail: format!(
                        "unconverged bidiagonal subblock [{cur_lo}..={cur_hi}] (max |e| = {max_e:.3e})"
                    ),
                });
            }
            sweeps += 1;

            let m_sub = (cur_hi - cur_lo + 1) as f64;
            let smin_est = sminoa / m_sub.sqrt();

            // Lock chase direction (`LAPACK dbdsqr IDIR`) for the lifetime of `[cur_lo..=cur_hi]`
            // so equal-end blocks never oscillate between QR and QL:
            // - `|d[cur_lo]| >= |d[cur_hi]|` -> chase `cur_lo -> cur_hi` (deflating `e[cur_hi - 1]`),
            // - `|d[cur_lo]| <  |d[cur_hi]|` -> chase `cur_hi -> cur_lo` (deflating `e[cur_lo]`).
            let forward = match locked_bounds {
                Some((lo_prev, hi_prev, dir)) if lo_prev == cur_lo && hi_prev == cur_hi => dir,
                _ => {
                    let dir = d[cur_lo].abs() >= d[cur_hi].abs();
                    locked_bounds = Some((cur_lo, cur_hi, dir));
                    dir
                }
            };

            // Use Demmel–Kahan zero-shift QR whenever the subblock has wide singular-value spread
            // so tiny singular values retain full relative precision; otherwise compute Wilkinson
            // 2x2 smallest-singular-value shift at the target chase end.
            let mut shift = 0.0_f64;
            if smin_est > smax / (m_sub * 100.0) {
                let sll = if forward {
                    svd_2x2_upper(d[cur_hi - 1], e[cur_hi - 1], d[cur_hi]).ssmin
                } else {
                    svd_2x2_upper(d[cur_lo], e[cur_lo], d[cur_lo + 1]).ssmin
                };
                let d_start = if forward {
                    d[cur_lo].abs()
                } else {
                    d[cur_hi].abs()
                };
                if sll > 0.0 && d_start > 0.0 {
                    let ratio_max = sll / smax;
                    // With a locked direction, a clustered target shift can equal or
                    // slightly exceed |d_start|. Forcing zero shifts here can stall.
                    // Allow either sign and zero, but reject overflow in the first
                    // sweep component when the endpoints differ widely in scale.
                    let initial_f = (d_start - sll) * (1.0 + sll / d_start);
                    if ratio_max * ratio_max > f64::EPSILON && initial_f.is_finite() {
                        shift = sll;
                    }
                }
            }

            if shift == 0.0 {
                if forward {
                    zero_shift_sweep_forward(
                        d,
                        e,
                        u.reborrow_mut(),
                        vt.reborrow_mut(),
                        cur_lo,
                        cur_hi,
                    )?;
                } else {
                    zero_shift_sweep_backward(
                        d,
                        e,
                        u.reborrow_mut(),
                        vt.reborrow_mut(),
                        cur_lo,
                        cur_hi,
                    )?;
                }
            } else if forward {
                shifted_sweep_forward(
                    d,
                    e,
                    u.reborrow_mut(),
                    vt.reborrow_mut(),
                    cur_lo,
                    cur_hi,
                    shift,
                )?;
            } else {
                shifted_sweep_backward(
                    d,
                    e,
                    u.reborrow_mut(),
                    vt.reborrow_mut(),
                    cur_lo,
                    cur_hi,
                    shift,
                )?;
            }
        }

        if blk_shift != 0 {
            for dv in &mut d[lo_blk..=hi_outer] {
                let unscaled = scale_by_pow2_exp(*dv, -blk_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "bidiag_svd_qr singular value overflowed during block unscaling"
                            .to_owned(),
                    });
                }
                *dv = unscaled;
            }
        }

        hi_outer = lo_blk;
    }

    // Absorb negative diagonal signs into `u` (or `vt` if `u` is unaccumulated) and canonicalize `-0.0`.
    for (j, dj) in d.iter_mut().enumerate() {
        if *dj < 0.0 {
            *dj = -*dj;
            if want_u {
                negate_col(u.reborrow_mut(), j);
            } else if want_vt {
                negate_row(vt.reborrow_mut(), j);
            }
        } else if *dj == 0.0 {
            *dj = 0.0;
        }
    }

    // Sort singular values non-increasing (`d[0] >= d[1] >= ... >= d[k - 1] >= 0.0`), permuting
    // columns of `u` and rows of `vt` in lockstep.
    let u_rows = u.nrows();
    let vt_cols = vt.ncols();
    for i in 0..(k - 1) {
        let mut max_idx = i;
        let mut max_val = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj > max_val {
                max_val = dj;
                max_idx = j;
            }
        }
        if max_idx != i {
            d.swap(i, max_idx);
            if want_u {
                for r in 0..u_rows {
                    let tmp = u[(r, i)];
                    u[(r, i)] = u[(r, max_idx)];
                    u[(r, max_idx)] = tmp;
                }
            }
            if want_vt {
                for c in 0..vt_cols {
                    let tmp = vt[(i, c)];
                    vt[(i, c)] = vt[(max_idx, c)];
                    vt[(max_idx, c)] = tmp;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::bidiag_svd_qr;
    use linearspan_blas::gemm;
    use linearspan_core::{Mat, Par};

    #[test]
    fn clustered_bidiagonal_converges_with_shift_at_start_magnitude() {
        let diag = [1.0, 1.0 + 512.0 * f64::EPSILON, 1.0];
        let off = [32.0 * f64::EPSILON; 2];
        let (mut d, mut e) = (diag, off);
        let mut u = Mat::identity(3, 3);
        let mut vt = Mat::identity(3, 3);
        bidiag_svd_qr(&mut d, &mut e, u.as_mut(), vt.as_mut()).unwrap();
        assert_eq!(e, [0.0; 2]);
        assert!(d[0] >= d[1] && d[1] >= d[2] && d[2] > 0.0);

        let us = Mat::from_fn(3, 3, |i, j| u[(i, j)] * d[j]);
        let recon = gemm(us.as_ref(), vt.as_ref(), Par::Seq).unwrap();
        let utu = gemm(u.as_ref().transpose(), u.as_ref(), Par::Seq).unwrap();
        let vtv = gemm(vt.as_ref(), vt.as_ref().transpose(), Par::Seq).unwrap();
        let tol = 16.0 * f64::EPSILON;
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j {
                    diag[i]
                } else if j == i + 1 {
                    off[i]
                } else {
                    0.0
                };
                let identity = if i == j { 1.0 } else { 0.0 };
                assert!((recon[(i, j)] - expected).abs() <= tol);
                assert!((utu[(i, j)] - identity).abs() <= tol);
                assert!((vtv[(i, j)] - identity).abs() <= tol);
            }
        }
    }
}
