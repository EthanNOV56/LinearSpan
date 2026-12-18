//! Demmel–Kahan zero-shift and Golub–Kahan Wilkinson-shift implicit bidiagonal SVD solver
//! (`LAPACK dbdsqr` + `dlasv2` equivalent).
//!
//! [`bidiag_svd_qr`] solves small bidiagonal systems and the leaf subproblems
//! of the divide-and-conquer solver.

use linearspan_blas::{apply_givens_cols, apply_givens_rows, blas1::with_fma, givens_rotation};
use linearspan_core::{Error, MatMut, Result, validate_finite_slice_named};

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
#[inline(always)]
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

    // The larger component of each pair is of order one except for
    // (l, m). If fa > ha, binary64 spacing gives l >= 2^-53. If they
    // coincide, take abs(m) directly since both squares can underflow.
    let hypot = |x: f64, y: f64| (x * x + y * y).sqrt();
    let (ssmin, ssmax, clt, slt, crt, srt) = if ga < fa {
        // `ga < fa` (note `fa > 0` strictly).
        let m = gt / ft;
        let s = hypot(t, m);
        let r = if l == 0.0 { m.abs() } else { hypot(l, m) };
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
        let l_hyp = hypot(t_val, 2.);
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
        let s_bar = hypot(1., t * inv_ma);
        let r_bar = if l == 0.0 { 1.0 } else { hypot(1., l * inv_ma) };
        let a_bar = 0.5 * (s_bar + r_bar);
        let ssmin = (ha / a_bar) * inv_ma;
        let ssmax = ga * a_bar;

        let t_bar = (1.0 / (s_bar + t * inv_ma) + 1.0 / (r_bar + l * inv_ma)) * (inv_ma + a_bar);
        let two_na = 2.0 * inv_ma;
        let hyp = hypot(two_na, t_bar);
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

// The restriction of the adjugate to the two remaining directions
// is a general 2x2. Triangularize it once and reuse the terminal SVD.
pub(super) fn leading_pair([[a, b], [c, d]]: [[f64; 2]; 2]) -> (f64, [f64; 2], [f64; 2]) {
    use linearspan_blas::givens::apply_givens_pair;
    let (cos, sin, f) = givens_rotation(a, c);
    let (g, h) = apply_givens_pair(cos, sin, b, d);
    let s = svd_2x2_upper(f, g, h);
    let (x, y) = apply_givens_pair(cos, -sin, s.csl, s.snl);
    (
        s.s0.abs(),
        [x * s.s0.signum(), y * s.s0.signum()],
        [s.csr, s.snr],
    )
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
#[inline(always)]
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
#[inline(always)]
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
#[inline(always)]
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

    // Delay each left basis rotation until the following right
    // coefficients are ready. This overlaps the scalar chase with
    // independent vector updates and preserves each basis's order.
    let (mut prev_c, mut prev_s) = (1., 0.);
    for i in lo..hi {
        let (c_r, s_r, r_r) = givens_rotation(f, g);
        if i > lo {
            if want_u {
                apply_givens_cols(u.reborrow_mut(), i - 1, i, prev_c, prev_s)?;
            }
            e[i - 1] = r_r;
        }
        let di = d[i];
        let ei = e[i];
        f = c_r.mul_add(di, s_r * ei);
        e[i] = c_r.mul_add(ei, -s_r * di);
        g = s_r * d[i + 1];
        d[i + 1] *= c_r;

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

        if want_vt {
            apply_givens_rows(vt.reborrow_mut(), i, i + 1, c_r, s_r)?;
        }
        (prev_c, prev_s) = (c_l, s_l);
    }

    if want_u {
        apply_givens_cols(u.reborrow_mut(), hi - 1, hi, prev_c, prev_s)?;
    }
    e[hi - 1] = f;
    Ok(())
}

/// Standard Golub–Kahan shifted implicit QL sweep (`hi -> lo`, `shift > 0`).
#[inline(always)]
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

    // Delay each right basis rotation until the following left
    // coefficients are ready. This overlaps the scalar chase with
    // independent vector updates and preserves each basis's order.
    let (mut prev_c, mut prev_s) = (1., 0.);
    for i in ((lo + 1)..=hi).rev() {
        let (c_l, s_l, r_l) = givens_rotation(f, g);
        if i < hi {
            if want_vt {
                apply_givens_rows(vt.reborrow_mut(), i, i + 1, prev_c, -prev_s)?;
            }
            e[i] = r_l;
        }
        let di = d[i];
        let ei1 = e[i - 1];
        f = c_l.mul_add(di, s_l * ei1);
        e[i - 1] = c_l.mul_add(ei1, -s_l * di);
        g = s_l * d[i - 1];
        d[i - 1] *= c_l;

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

        if want_u {
            apply_givens_cols(u.reborrow_mut(), i - 1, i, c_l, -s_l)?;
        }
        (prev_c, prev_s) = (c_r, s_r);
    }

    if want_vt {
        apply_givens_rows(vt.reborrow_mut(), lo, lo + 1, prev_c, -prev_s)?;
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

#[derive(Debug, PartialEq)]
enum BlockStep {
    Split(usize),
    Sweep { peak: f64, allow_shift: bool },
}

#[inline]
fn split_threshold(scale: f64) -> f64 {
    (8. * f64::EPSILON * scale).max(f64::from_bits(1))
}

// Let D = max |d| and t = D/64. Require both diagonals next to
// every edge e to exceed |e| + 2t. In either direction mu >= t gives
//   |d'| mu / (mu + |e|) >= t (|e| + 2t) / (|e| + t) >= t (1 + 1/65).
// The exponent guard keeps these operations normal. The margin covers
// their rounding, and 2t is exact so rounding a gap cannot admit a
// smaller difference. For a block of length m, sminoa / sqrt(m) is
// at least t / sqrt(m) > D / (100m), which passes the shift screen.
// Also mu <= |d| <= D, so edges above the peak threshold cannot split.
#[inline]
fn dominant_peak(d: &[f64], e: &[f64]) -> Option<f64> {
    let mut left = d[0].abs();
    let mut peak = left;
    let mut gap = left;
    let mut smallest_edge = f64::INFINITY;
    for (&next, &off) in d[1..].iter().zip(e) {
        let right = next.abs();
        let edge = off.abs();
        let near = if left < right { left } else { right };
        if near > edge {
            if near - edge < gap {
                gap = near - edge;
            }
        } else {
            return None;
        }
        if right > peak {
            peak = right;
        }
        if edge < smallest_edge {
            smallest_edge = edge;
        }
        left = right;
    }
    ((crate::pow2_f64(-400)..crate::pow2_f64(400)).contains(&peak)
        && gap > peak / 32.
        && smallest_edge > split_threshold(peak))
    .then_some(peak)
}

// A forward split always takes precedence. The last edge is the
// first backward candidate, and in a forward pass mu[j] <= |d[j]|.
// Only take it early when that bound rules out every prior split.
#[inline]
fn block_step(d: &[f64], e: &[f64]) -> BlockStep {
    let last = e.len() - 1;
    if e[0].abs() <= split_threshold(d[0].abs()) {
        return BlockStep::Split(0);
    }
    if e[last].abs() <= split_threshold(d[last + 1].abs())
        && (1..last).all(|j| e[j].abs() > split_threshold(d[j].abs()))
    {
        return BlockStep::Split(last);
    }
    if let Some(peak) = dominant_peak(d, e) {
        return BlockStep::Sweep {
            peak,
            allow_shift: true,
        };
    }
    relative_step(d, e)
}

// Demmel–Kahan forward and backward estimates in lockstep.
fn relative_step(d: &[f64], e: &[f64]) -> BlockStep {
    let mut mu = d[0].abs();
    let mut lam = d[e.len()].abs();
    let mut peak = lam;
    let mut sminoa = mu.min(lam);
    let mut backward = None;
    for (j, k) in (0..e.len()).zip((0..e.len()).rev()) {
        let aej = e[j].abs();
        let aek = e[k].abs();
        peak = peak.max(d[j].abs()).max(aej);
        if aej <= split_threshold(mu) {
            return BlockStep::Split(j);
        }
        if backward.is_none() && aek <= split_threshold(lam) {
            backward = Some(k);
        }
        mu = d[j + 1].abs() * (mu / (mu + aej));
        lam = d[k].abs() * (lam / (lam + aek));
        sminoa = sminoa.min(mu).min(lam);
    }
    if let Some(j) = backward {
        return BlockStep::Split(j);
    }
    let m = d.len() as f64;
    BlockStep::Sweep {
        peak,
        allow_shift: sminoa / m.sqrt() > peak / (m * 100.),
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
    outer_shift: i32,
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
        d[0] = super::range::restore(d[0], outer_shift)?;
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

    let mut end = k;
    while end > 0 {
        let hi_outer = end - 1;
        // Peel off already-converged trailing superdiagonal entries.
        if hi_outer == 0 || e[hi_outer - 1] == 0.0 {
            d[hi_outer] = super::range::restore(d[hi_outer], outer_shift)?;
            end = hi_outer;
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
            end = lo_blk;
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

        // Restore each converged value exactly once as it leaves the active block.
        let mut cur_hi = hi_outer;
        let mut locked_bounds: Option<(usize, usize, bool)> = None;
        loop {
            if cur_hi == lo_blk || e[cur_hi - 1] == 0.0 {
                d[cur_hi] = super::range::restore(d[cur_hi], outer_shift + blk_shift)?;
                if cur_hi == lo_blk {
                    break;
                }
                cur_hi -= 1;
                continue;
            }

            let mut cur_lo = cur_hi;
            while cur_lo > lo_blk && e[cur_lo - 1] != 0.0 {
                cur_lo -= 1;
            }

            // Step A: Closed-form 2x2 SVD (`dlasv2`) whenever `cur_hi == cur_lo + 1`.
            if cur_hi == cur_lo + 1 {
                let (f, g, h) = (d[cur_lo], e[cur_lo], d[cur_hi]);
                let svd2 = svd_2x2_upper(f, g, h);
                (d[cur_lo], d[cur_hi]) = super::range::restore_pair(
                    [f, g, h],
                    svd2.s0,
                    svd2.s1,
                    outer_shift + blk_shift,
                )?;
                e[cur_lo] = 0.0;
                if want_u {
                    apply_givens_cols(u.reborrow_mut(), cur_lo, cur_hi, svd2.csl, svd2.snl)?;
                }
                if want_vt {
                    apply_givens_rows(vt.reborrow_mut(), cur_lo, cur_hi, svd2.csr, svd2.snr)?;
                }
                if cur_lo == lo_blk {
                    break;
                }
                cur_hi = cur_lo - 1;
                locked_bounds = None;
                continue;
            }

            // Step B: Exact zero-diagonal decoupling inside `cur_lo..=cur_hi`.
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

            // Step C. Relative deflation and shift screening.
            let (smax, allow_shift) = match block_step(&d[cur_lo..=cur_hi], &e[cur_lo..cur_hi]) {
                BlockStep::Split(j) => {
                    e[cur_lo + j] = 0.0;
                    locked_bounds = None;
                    continue;
                }
                BlockStep::Sweep { peak, allow_shift } => (peak, allow_shift),
            };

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
            if allow_shift {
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

            // Dispatch once per sweep so the scalar chase and the basis
            // updates use the same hardware FMA path where available.
            with_fma(
                #[inline(always)]
                || {
                    let (left, right) = (u.reborrow_mut(), vt.reborrow_mut());
                    match (forward, shift == 0.0) {
                        (true, true) => zero_shift_sweep_forward(d, e, left, right, cur_lo, cur_hi),
                        (false, true) => {
                            zero_shift_sweep_backward(d, e, left, right, cur_lo, cur_hi)
                        }
                        (true, false) => {
                            shifted_sweep_forward(d, e, left, right, cur_lo, cur_hi, shift)
                        }
                        (false, false) => {
                            shifted_sweep_backward(d, e, left, right, cur_lo, cur_hi, shift)
                        }
                    }
                },
            )?;
        }

        end = lo_blk;
    }

    // Absorb negative diagonal signs into `u` (or `vt` if `u` is unaccumulated) before sorting.
    for (j, dj) in d.iter_mut().enumerate() {
        if *dj < 0.0 {
            *dj = -*dj;
            if want_u {
                negate_col(u.reborrow_mut(), j);
            } else if want_vt {
                negate_row(vt.reborrow_mut(), j);
            }
        }
    }
    super::dc::sort_svd_descending_in_place(d, u, vt)
}

#[cfg(test)]
mod tests {
    use super::{bidiag_svd_qr, svd_2x2_upper};
    use linearspan_blas::gemm;
    use linearspan_core::{Mat, Par};

    #[test]
    fn shortcut_preserves_the_relative_split_order_and_shift_test() {
        use super::{BlockStep, block_step, dominant_peak, relative_step};
        let threshold = 8. * f64::EPSILON;
        let low = f64::from_bits(threshold.to_bits() - 1);
        let high = f64::from_bits(threshold.to_bits() + 1);
        let edge: f64 = 1. - 1. / 32.;
        let inside = f64::from_bits(edge.to_bits() - 1);
        let outside = f64::from_bits(edge.to_bits() + 1);
        let d = [1., -1., 1., -1., 1.];
        assert_eq!(dominant_peak(&d, &[inside, -high, high, inside]), Some(1.));
        for bound in [0., low, threshold, edge, outside, 2.] {
            assert_eq!(dominant_peak(&d, &[inside, bound, high, inside]), None);
        }
        // The split at the trailing end qualifies backward but a
        // forward split in the middle has priority.
        assert_eq!(
            block_step(&d, &[0.25, low / 2., 0.25, low]),
            BlockStep::Split(1)
        );
        for exp in [-1000, -401, -400, -399, 0, 399, 400, 401, 1000] {
            let scale = crate::pow2_f64(exp);
            for a in [low, threshold, high, 0.25, inside, edge, outside] {
                for b in [low / 2., low, threshold, high, 0.5, outside] {
                    let off = [a, -b, a, b].map(|x| x * scale);
                    for small in [1., 0.5, 1e-6] {
                        let diag = [1., -small, 1., -1., 1.].map(|x| x * scale);
                        assert_eq!(block_step(&diag, &off), relative_step(&diag, &off));
                    }
                }
            }
        }
    }

    #[test]
    fn two_by_two_rotations_keep_the_signed_determinant_across_scales() {
        let near = f64::from_bits(1.0_f64.to_bits() - 1);
        let tiny = 2.0_f64.powi(-580);
        // With equal diagonals, squaring the small off-diagonal ratio
        // would erase it. One ulp away, use the nonzero relative gap.
        for (f, g, h) in [
            (1., tiny, 1.),
            (-1., -tiny, near),
            (near, tiny, -1.),
            (1., -1., tiny),
            (-tiny, 4., 1.),
        ] {
            for shift in [-360, 0, 360] {
                let scale = 2.0_f64.powi(shift);
                let x = svd_2x2_upper(f * scale, g * scale, h * scale);
                let tol = 8. * f64::EPSILON;
                for (c, s) in [(x.csl, x.snl), (x.csr, x.snr)] {
                    assert!((c * c + s * s - 1.).abs() <= tol);
                }
                let det = (x.s0 / scale) * (x.s1 / scale);
                assert!((det / (f * h) - 1.).abs() <= tol);
                assert!(x.s0.abs() >= x.ssmin && x.ssmin > 0.);
            }
        }
    }

    #[test]
    fn clustered_bidiagonal_converges_with_shift_at_start_magnitude() {
        let diag = [1.0, 1.0 + 512.0 * f64::EPSILON, 1.0];
        let off = [32.0 * f64::EPSILON; 2];
        let (mut d, mut e) = (diag, off);
        let mut u = Mat::identity(3, 3);
        let mut vt = Mat::identity(3, 3);
        bidiag_svd_qr(&mut d, &mut e, u.as_mut(), vt.as_mut(), 0).unwrap();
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
