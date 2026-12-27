//! Iterative refinement (`dporfs`-style) for [`Cholesky`] and [`EquilibratedCholesky`], plus
//! blocked row-panel quadratic forms $\operatorname{diag}(A M^{-1} A^\top)$ without full $m \times n$
//! temporary allocation.

use linearspan_blas::{
    blas1::with_fma,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    compensated_sym_lower_residual_eft, transpose_tile_col_to_row, trsv_lower_in_place,
};
use linearspan_core::{
    ColMut, ColRef, Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    exact::scaled_triple_sum, two_prod_fma, two_sum, validate_finite_mat_named,
    validate_finite_slice_named,
};

use super::{Cholesky, EquilibratedCholesky, validate_triangle};
use crate::{ilog2_floor_pos, pow2_f64, scale_by_pow2_exp, scaled::Scaled};

/// Maximum iterative-refinement correction steps per [`Cholesky::solve_refined_into`] or
/// [`EquilibratedCholesky::solve_refined_into`] call.
const MAX_REFINE_STEPS: usize = 4;

/// Bounded row-panel width for [`Cholesky::row_quad_form_inv_into`].
#[cfg(not(miri))]
const QUAD_PANEL_COLS: usize = 64;
#[cfg(miri)]
const QUAD_PANEL_COLS: usize = 16;

/// Diagonal block size for in-frame left lower-triangular solves inside
/// [`Cholesky::row_quad_form_inv_into`].
#[cfg(not(miri))]
const QUAD_DIAG_NB: usize = 32;
#[cfg(miri)]
const QUAD_DIAG_NB: usize = 16;

const ORD_FIRST: u64 = (1023 - 280) << 52;
const ORD_END: u64 = (1023 + 280) << 52;

#[inline(always)]
const fn ord_bad_bits(v: f64) -> u64 {
    let u = v.to_bits() & (u64::MAX >> 1);
    (u.wrapping_sub(ORD_FIRST) | (ORD_END - 1).wrapping_sub(u)) & u.wrapping_neg()
}

#[inline(always)]
const fn is_ordinary(v: f64) -> bool {
    ord_bad_bits(v) >> 63 == 0
}

#[inline]
fn slice_is_ordinary(xs: &[f64]) -> bool {
    xs.iter().fold(true, |ok, &v| ok & is_ordinary(v))
}

fn lower_is_ordinary(a: MatRef<'_, f64>) -> bool {
    let n = a.nrows();
    if let Some((data, ld)) = a.try_strided_col_major() {
        for j in 0..n {
            let col = &data[j * ld + j..j * ld + n];
            if !slice_is_ordinary(col) {
                return false;
            }
        }
        return true;
    }
    if let Some((data, ld)) = a.try_strided_row_major() {
        for i in 0..n {
            let row = &data[i * ld..=i * ld + i];
            if !slice_is_ordinary(row) {
                return false;
            }
        }
        return true;
    }
    for j in 0..n {
        for i in j..n {
            if !is_ordinary(a[(i, j)]) {
                return false;
            }
        }
    }
    true
}

/// Non-negative normalized magnitude `mant * 2^exp` (`mant == 0.0` or `1.0 <= mant < 2.0`),
/// ordered lexicographically by `(exp, mant)` with zero overflow or underflow risk.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ScaledMag {
    mant: f64,
    exp: i64,
}

impl ScaledMag {
    const ZERO: Self = Self { mant: 0.0, exp: 0 };

    #[inline]
    fn from_mant_exp(mant: f64, exp: i64) -> Self {
        if mant == 0.0 {
            Self::ZERO
        } else {
            Self {
                mant: mant.abs(),
                exp,
            }
        }
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        if other.is_less_than(self) {
            self
        } else {
            other
        }
    }

    #[inline]
    fn is_less_than(self, other: Self) -> bool {
        if self.mant == 0.0 {
            return other.mant > 0.0;
        }
        if other.mant == 0.0 {
            return false;
        }
        if self.exp != other.exp {
            self.exp < other.exp
        } else {
            self.mant < other.mant
        }
    }
}

/// Exact overflow/underflow-safe `max_i (|delta[i]| * 2^{w_exp(i)}) / max_i (|x[i]| * 2^{w_exp(i)})`
/// across arbitrary exponent spans.
#[cold]
fn weighted_inf_ratio_exact(delta: &[f64], x: &[f64], w_exp: impl Fn(usize) -> i32) -> f64 {
    let mut max_d = Scaled::ZERO;
    let mut max_x = Scaled::ZERO;
    for (i, (&di, &xi)) in delta.iter().zip(x).enumerate() {
        let shift = i64::from(w_exp(i));
        if di != 0.0 {
            let sd = Scaled::new(di.abs(), shift);
            if max_d.mant == 0.0
                || sd.exp > max_d.exp
                || (sd.exp == max_d.exp && sd.mant > max_d.mant)
            {
                max_d = sd;
            }
        }
        if xi != 0.0 {
            let sx = Scaled::new(xi.abs(), shift);
            if max_x.mant == 0.0
                || sx.exp > max_x.exp
                || (sx.exp == max_x.exp && sx.mant > max_x.mant)
            {
                max_x = sx;
            }
        }
    }
    if max_d.mant == 0.0 {
        return 0.0;
    }
    if max_x.mant == 0.0 {
        return f64::INFINITY;
    }
    let q = max_d.div(max_x);
    if q.exp > 1023 {
        f64::INFINITY
    } else if q.exp < -1074 {
        0.0
    } else {
        scale_by_pow2_exp(q.mant, q.exp as i32)
    }
}

/// Fast `||delta||_inf / ||x||_inf` with automatic exact fallback on extreme scales.
#[inline]
fn unscaled_inf_ratio(delta: &[f64], x: &[f64]) -> f64 {
    let mut max_d = 0.0_f64;
    let mut max_x = 0.0_f64;
    for (&di, &xi) in delta.iter().zip(x) {
        max_d = max_d.max(di.abs());
        max_x = max_x.max(xi.abs());
    }
    if max_d == 0.0 {
        return 0.0;
    }
    if max_x == 0.0 {
        return f64::INFINITY;
    }
    let q = max_d / max_x;
    if q.is_finite() && q > 0.0 {
        q
    } else {
        weighted_inf_ratio_exact(delta, x, |_| 0)
    }
}

/// Compute `max_i (|delta[i]| * 2^{w_exp(i)}) / max_i (|x[i]| * 2^{w_exp(i)})`, using direct
/// `pow2_f64` scaling when `fast_range` holds and falling back to [`weighted_inf_ratio_exact`]
/// on any wide-exponent or extreme-scale entry.
#[inline]
fn weighted_inf_ratio(
    delta: &[f64],
    x: &[f64],
    fast_range: bool,
    w_exp: impl Fn(usize) -> i32,
) -> f64 {
    if fast_range {
        let mut max_d = 0.0_f64;
        let mut max_x = 0.0_f64;
        let mut safe = true;
        for (i, (&di, &xi)) in delta.iter().zip(x).enumerate() {
            let sh = w_exp(i);
            if !(-450..=450).contains(&sh) {
                safe = false;
                break;
            }
            let s = pow2_f64(sh);
            let sd = di.abs() * s;
            let sx = xi.abs() * s;
            if (di != 0.0 && (sd == 0.0 || !sd.is_finite()))
                || (xi != 0.0 && (sx == 0.0 || !sx.is_finite()))
            {
                safe = false;
                break;
            }
            max_d = max_d.max(sd);
            max_x = max_x.max(sx);
        }
        if safe {
            if max_d == 0.0 {
                return 0.0;
            }
            if max_x == 0.0 {
                return f64::INFINITY;
            }
            let q = max_d / max_x;
            if q.is_finite() && q > 0.0 {
                return q;
            }
        }
    }
    weighted_inf_ratio_exact(delta, x, w_exp)
}

/// Fast-path row certification check (`|r_est| in [2^-900, 2^960]` with Ogita–Rump–Oishi
/// Theorem 4.3 `steps_sq * mag <= 2^84 * |r_est|`, or exact zero with `mag == 0`).
#[inline(always)]
fn row_fast_certified(r_est: f64, mag: f64, steps_sq: f64) -> bool {
    const MIN: f64 = pow2_f64(-900);
    const MAX: f64 = pow2_f64(960);
    const COND_SCALE: f64 = pow2_f64(84);
    let abs_r = r_est.abs();
    ((MIN..=MAX).contains(&abs_r) && steps_sq * mag <= COND_SCALE * abs_r)
        || (r_est == 0.0 && mag == 0.0)
}

#[inline]
fn fast_residual_equil_norm(residual: &[f64], row_exp: impl Fn(usize) -> i32) -> ScaledMag {
    let mut equil_norm = ScaledMag::ZERO;
    for (i, &r) in residual.iter().enumerate() {
        if r != 0.0 {
            let e = ilog2_floor_pos(r);
            let mant = scale_by_pow2_exp(r, -e);
            equil_norm = equil_norm.max(ScaledMag::from_mant_exp(
                mant,
                i64::from(e) + i64::from(row_exp(i)),
            ));
        }
    }
    equil_norm
}

/// Certify row `i` of the single-pass symmetric-lower `Dot2` residual estimate `(r_est, mag)`
/// for $r = b - A x$ via Ogita–Rump–Oishi Theorem 4.3 (`steps = n + 5`), returning normalized
/// `(mant, exp)` with `r_est == mant * 2^exp`, or `None` if deep cancellation or extreme
/// residual scale requires exact [`scaled_triple_sum`] replay on that row.
#[inline]
fn certify_residual_row(r_est: f64, mag: f64, n: usize) -> Option<(f64, i32)> {
    const MIN: f64 = pow2_f64(-900);
    const MAX: f64 = pow2_f64(960);
    // By Ogita–Rump–Oishi Theorem 4.3, `|(s + c) - r_exact| <= gamma_{2*(n+5)}^2 * mag
    // < 4.01 * steps^2 * 2^-106 * mag`. Because backward-stable Cholesky iterates already cancel
    // ~53 leading bits (`|r_i| ~ 2^-53 * mag_i`), `COND_SCALE = 2^84` (`104 - 20`) certifies >= 20
    // accurate mantissa bits (`rel_err < 9.6e-7`) on normal residuals while routing genuine
    // super-cancellation (`r_est == 0` with `mag > 0`, or >66..76 bits of cancellation) per-row
    // to exact `scaled_triple_sum`.
    const COND_SCALE: f64 = pow2_f64(84);

    let abs_r = r_est.abs();
    let steps = (n + 5) as f64;
    if (MIN..=MAX).contains(&abs_r)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= COND_SCALE * abs_r
    {
        let e = ilog2_floor_pos(r_est);
        return Some((scale_by_pow2_exp(r_est, -e), e));
    }
    if r_est == 0.0 && mag == 0.0 {
        return Some((0.0, 0));
    }
    None
}

#[cold]
fn exact_residual_row(a: MatRef<'_, f64>, bi: f64, x: &[f64], i: usize) -> Result<(f64, i32)> {
    let n = x.len();
    let terms = core::iter::once([bi, 1.0, 1.0])
        .chain((0..n).map(|j| [-a[(i.max(j), i.min(j))], x[j], 1.0]));
    scaled_triple_sum(terms)
}

#[inline(always)]
fn merge_dot2(s_a: f64, c_a: f64, m_a: f64, s_b: f64, c_b: f64, m_b: f64) -> (f64, f64, f64) {
    let (s, e) = two_sum(s_a, s_b);
    (s, (c_a + c_b) + e, m_a + m_b)
}

#[inline(always)]
fn eft_acc(s: &mut f64, c: &mut f64, m: &mut f64, a: f64, nx: f64) {
    let (p, ep) = two_prod_fma(a, nx);
    let (ns, es) = two_sum(*s, p);
    *s = ns;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn two_prod_fma4(a: [f64; 4], b: f64) -> ([f64; 4], [f64; 4]) {
    let p = [a[0] * b, a[1] * b, a[2] * b, a[3] * b];
    let e = [
        a[0].mul_add(b, -p[0]),
        a[1].mul_add(b, -p[1]),
        a[2].mul_add(b, -p[2]),
        a[3].mul_add(b, -p[3]),
    ];
    (p, e)
}

#[inline(always)]
fn two_prod_fma4_vec(a: [f64; 4], b: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    let p = [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]];
    let e = [
        a[0].mul_add(b[0], -p[0]),
        a[1].mul_add(b[1], -p[1]),
        a[2].mul_add(b[2], -p[2]),
        a[3].mul_add(b[3], -p[3]),
    ];
    (p, e)
}

#[inline(always)]
fn two_sum4(a: [f64; 4], b: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    let s = [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let bb = [s[0] - a[0], s[1] - a[1], s[2] - a[2], s[3] - a[3]];
    let e = [
        (a[0] - (s[0] - bb[0])) + (b[0] - bb[0]),
        (a[1] - (s[1] - bb[1])) + (b[1] - bb[1]),
        (a[2] - (s[2] - bb[2])) + (b[2] - bb[2]),
        (a[3] - (s[3] - bb[3])) + (b[3] - bb[3]),
    ];
    (s, e)
}

#[inline(always)]
fn reduce_dot2_4(ds: [f64; 4], dc: [f64; 4], dm: [f64; 4]) -> (f64, f64, f64) {
    let (s01, c01, m01) = merge_dot2(ds[0], dc[0], dm[0], ds[1], dc[1], dm[1]);
    let (s23, c23, m23) = merge_dot2(ds[2], dc[2], dm[2], ds[3], dc[3], dm[3]);
    merge_dot2(s01, c01, m01, s23, c23, m23)
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Inner 2x2 lower-block EFT accumulator is inlined directly into the with_fma residual sweep."
)]
fn eft_sym_block_2x2(
    r_est: &mut [f64],
    comp: &mut [f64],
    mag: &mut [f64],
    base: usize,
    nx0: f64,
    nx1: f64,
    a00: f64,
    a10: f64,
    a11: f64,
) {
    let i0 = base;
    let i1 = base + 1;
    eft_acc(&mut r_est[i0], &mut comp[i0], &mut mag[i0], a00, nx0);
    eft_acc(&mut r_est[i1], &mut comp[i1], &mut mag[i1], a10, nx0);
    eft_acc(&mut r_est[i0], &mut comp[i0], &mut mag[i0], a10, nx1);
    eft_acc(&mut r_est[i1], &mut comp[i1], &mut mag[i1], a11, nx1);
}

/// Shared zero-spill `2`-stream single-basic-block `[f64; 4]` EFT kernel used by both
/// `ColMajor` (`j0, j0+1` over `j0+2..n`) and `RowMajor` (`i0, i0+1` over `0..i0`).
///
/// Monomorphizing `CHECK_ORD` removes all inner branches so LLVM SLP-vectorizes `two_prod_fma4`
/// and `two_sum4` into AVX2+FMA within `<= 14 / 16` YMM registers (`0` stack spills).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Inner 2-stream AVX2+FMA SLP EFT kernel operates directly on pre-sliced residual and matrix segments."
)]
fn eft_2stream_segment<const CHECK_ORD: bool>(
    s_slice: &mut [f64],
    c_slice: &mut [f64],
    m_slice: &mut [f64],
    x_slice: &[f64],
    a0_slice: &[f64],
    a1_slice: &[f64],
    nx0: f64,
    nx1: f64,
) -> ((f64, f64, f64), (f64, f64, f64), bool) {
    let (cs, rs) = s_slice.as_chunks_mut::<4>();
    let (cc, rc) = c_slice.as_chunks_mut::<4>();
    let (cm, rm) = m_slice.as_chunks_mut::<4>();
    let (cx, rx) = x_slice.as_chunks::<4>();
    let (c0, r0) = a0_slice.as_chunks::<4>();
    let (c1, r1) = a1_slice.as_chunks::<4>();

    let nc = cs
        .len()
        .min(cc.len())
        .min(cm.len())
        .min(cx.len())
        .min(c0.len())
        .min(c1.len());
    let (cs, cc, cm) = (&mut cs[..nc], &mut cc[..nc], &mut cm[..nc]);
    let (cx, c0, c1) = (&cx[..nc], &c0[..nc], &c1[..nc]);

    let mut ds0 = [0.0_f64; 4];
    let mut dc0 = [0.0_f64; 4];
    let mut dm0 = [0.0_f64; 4];
    let mut ds1 = [0.0_f64; 4];
    let mut dc1 = [0.0_f64; 4];
    let mut dm1 = [0.0_f64; 4];
    let mut bad = [0_u64; 4];

    for idx in 0..nc {
        let a0 = c0[idx];
        let a1 = c1[idx];
        if CHECK_ORD {
            for k in 0..4 {
                bad[k] |= ord_bad_bits(a0[k]) | ord_bad_bits(a1[k]);
            }
        }
        let (p0, e0) = two_prod_fma4(a0, nx0);
        let (p1, e1) = two_prod_fma4(a1, nx1);
        let (q, eq) = two_sum4(p0, p1);
        let (ns, es) = two_sum4(cs[idx], q);
        cs[idx] = ns;
        let mut vc = cc[idx];
        let mut vm = cm[idx];
        for k in 0..4 {
            vc[k] += (e0[k] + e1[k]) + (eq[k] + es[k]);
            vm[k] += p0[k].abs() + p1[k].abs();
        }
        cc[idx] = vc;
        cm[idx] = vm;

        let vx = cx[idx];
        let nxi = [-vx[0], -vx[1], -vx[2], -vx[3]];
        let (vp0, ve0) = two_prod_fma4_vec(a0, nxi);
        let (nds0, nes0) = two_sum4(ds0, vp0);
        ds0 = nds0;
        for k in 0..4 {
            dc0[k] += ve0[k] + nes0[k];
            dm0[k] += vp0[k].abs();
        }
        let (vp1, ve1) = two_prod_fma4_vec(a1, nxi);
        let (nds1, nes1) = two_sum4(ds1, vp1);
        ds1 = nds1;
        for k in 0..4 {
            dc1[k] += ve1[k] + nes1[k];
            dm1[k] += vp1[k].abs();
        }
    }

    let nr = rs
        .len()
        .min(rc.len())
        .min(rm.len())
        .min(rx.len())
        .min(r0.len())
        .min(r1.len());
    let (rs, rc, rm) = (&mut rs[..nr], &mut rc[..nr], &mut rm[..nr]);
    let (rx, r0, r1) = (&rx[..nr], &r0[..nr], &r1[..nr]);
    for idx in 0..nr {
        let a0 = r0[idx];
        let a1 = r1[idx];
        if CHECK_ORD {
            bad[0] |= ord_bad_bits(a0) | ord_bad_bits(a1);
        }
        let (p0, e0) = two_prod_fma(a0, nx0);
        let (p1, e1) = two_prod_fma(a1, nx1);
        let (q, eq) = two_sum(p0, p1);
        let (ns, es) = two_sum(rs[idx], q);
        rs[idx] = ns;
        rc[idx] += (e0 + e1) + (eq + es);
        rm[idx] += p0.abs() + p1.abs();

        let nxi = -rx[idx];
        eft_acc(&mut ds0[0], &mut dc0[0], &mut dm0[0], a0, nxi);
        eft_acc(&mut ds1[0], &mut dc1[0], &mut dm1[0], a1, nxi);
    }

    let ord_ok = !CHECK_ORD || (((bad[0] | bad[1]) | (bad[2] | bad[3])) >> 63 == 0);
    (
        reduce_dot2_4(ds0, dc0, dm0),
        reduce_dot2_4(ds1, dc1, dm1),
        ord_ok,
    )
}

#[inline(always)]
fn sym_lower_residual_eft_col_major_2way_inner<const CHECK_ORD: bool>(
    data: &[f64],
    ld: usize,
    b: &[f64],
    x: &[f64],
    r_est: &mut [f64],
    mag: &mut [f64],
    comp: &mut [f64],
) -> bool {
    let n = x.len();
    for i in 0..n {
        r_est[i] = b[i];
        comp[i] = 0.0;
        mag[i] = b[i].abs();
    }

    let mut j0 = 0_usize;
    while j0 + 2 <= n {
        let col0 = &data[j0 * ld..j0 * ld + n];
        let col1 = &data[(j0 + 1) * ld..(j0 + 1) * ld + n];
        let nx0 = -x[j0];
        let nx1 = -x[j0 + 1];

        let a00 = col0[j0];
        let a10 = col0[j0 + 1];
        let a11 = col1[j0 + 1];
        if CHECK_ORD && ((ord_bad_bits(a00) | ord_bad_bits(a10) | ord_bad_bits(a11)) >> 63 != 0) {
            return false;
        }
        eft_sym_block_2x2(r_est, comp, mag, j0, nx0, nx1, a00, a10, a11);

        let tail = j0 + 2;
        if tail < n {
            let ((s0, c0, m0), (s1, c1, m1), ord_ok) = eft_2stream_segment::<CHECK_ORD>(
                &mut r_est[tail..n],
                &mut comp[tail..n],
                &mut mag[tail..n],
                &x[tail..n],
                &col0[tail..n],
                &col1[tail..n],
                nx0,
                nx1,
            );
            if CHECK_ORD && !ord_ok {
                return false;
            }
            let (ns0, nc0, nm0) = merge_dot2(r_est[j0], comp[j0], mag[j0], s0, c0, m0);
            r_est[j0] = ns0;
            comp[j0] = nc0;
            mag[j0] = nm0;
            let (ns1, nc1, nm1) = merge_dot2(r_est[j0 + 1], comp[j0 + 1], mag[j0 + 1], s1, c1, m1);
            r_est[j0 + 1] = ns1;
            comp[j0 + 1] = nc1;
            mag[j0 + 1] = nm1;
        }
        j0 += 2;
    }

    if j0 < n {
        let col = &data[j0 * ld..j0 * ld + n];
        let nxj = -x[j0];
        let ajj = col[j0];
        if CHECK_ORD && (ord_bad_bits(ajj) >> 63 != 0) {
            return false;
        }
        eft_acc(&mut r_est[j0], &mut comp[j0], &mut mag[j0], ajj, nxj);
        let mut ds = 0.0_f64;
        let mut dc = 0.0_f64;
        let mut dm = 0.0_f64;
        let mut bad = 0_u64;
        for i in j0 + 1..n {
            let aij = col[i];
            if CHECK_ORD {
                bad |= ord_bad_bits(aij);
            }
            eft_acc(&mut r_est[i], &mut comp[i], &mut mag[i], aij, nxj);
            eft_acc(&mut ds, &mut dc, &mut dm, aij, -x[i]);
        }
        if CHECK_ORD && (bad >> 63 != 0) {
            return false;
        }
        let (ns, nc, nm) = merge_dot2(r_est[j0], comp[j0], mag[j0], ds, dc, dm);
        r_est[j0] = ns;
        comp[j0] = nc;
        mag[j0] = nm;
    }

    for (s, &c) in r_est.iter_mut().zip(comp.iter()) {
        *s += c;
    }
    true
}

#[inline(always)]
fn sym_lower_residual_eft_row_major_2way_inner<const CHECK_ORD: bool>(
    data: &[f64],
    ld: usize,
    b: &[f64],
    x: &[f64],
    r_est: &mut [f64],
    mag: &mut [f64],
    comp: &mut [f64],
) -> bool {
    let n = x.len();
    for i in 0..n {
        r_est[i] = b[i];
        comp[i] = 0.0;
        mag[i] = b[i].abs();
    }

    let mut i0 = 0_usize;
    while i0 + 2 <= n {
        let row0 = &data[i0 * ld..=i0 * ld + i0];
        let row1 = &data[(i0 + 1) * ld..=(i0 + 1) * ld + i0 + 1];
        let nx0 = -x[i0];
        let nx1 = -x[i0 + 1];

        if i0 > 0 {
            let ((s0, c0, m0), (s1, c1, m1), ord_ok) = eft_2stream_segment::<CHECK_ORD>(
                &mut r_est[..i0],
                &mut comp[..i0],
                &mut mag[..i0],
                &x[..i0],
                &row0[..i0],
                &row1[..i0],
                nx0,
                nx1,
            );
            if CHECK_ORD && !ord_ok {
                return false;
            }
            let (ns0, nc0, nm0) = merge_dot2(r_est[i0], comp[i0], mag[i0], s0, c0, m0);
            r_est[i0] = ns0;
            comp[i0] = nc0;
            mag[i0] = nm0;
            let (ns1, nc1, nm1) = merge_dot2(r_est[i0 + 1], comp[i0 + 1], mag[i0 + 1], s1, c1, m1);
            r_est[i0 + 1] = ns1;
            comp[i0 + 1] = nc1;
            mag[i0 + 1] = nm1;
        }

        let a00 = row0[i0];
        let a10 = row1[i0];
        let a11 = row1[i0 + 1];
        if CHECK_ORD && ((ord_bad_bits(a00) | ord_bad_bits(a10) | ord_bad_bits(a11)) >> 63 != 0) {
            return false;
        }
        eft_sym_block_2x2(r_est, comp, mag, i0, nx0, nx1, a00, a10, a11);
        i0 += 2;
    }

    if i0 < n {
        let row = &data[i0 * ld..=i0 * ld + i0];
        let nxi = -x[i0];
        let mut ds = 0.0_f64;
        let mut dc = 0.0_f64;
        let mut dm = 0.0_f64;
        let mut bad = 0_u64;
        for j in 0..i0 {
            let aij = row[j];
            if CHECK_ORD {
                bad |= ord_bad_bits(aij);
            }
            eft_acc(&mut ds, &mut dc, &mut dm, aij, -x[j]);
            eft_acc(&mut r_est[j], &mut comp[j], &mut mag[j], aij, nxi);
        }
        let aii = row[i0];
        if CHECK_ORD {
            bad |= ord_bad_bits(aii);
        }
        if CHECK_ORD && (bad >> 63 != 0) {
            return false;
        }
        eft_acc(&mut ds, &mut dc, &mut dm, aii, nxi);
        let (ns, nc, nm) = merge_dot2(r_est[i0], comp[i0], mag[i0], ds, dc, dm);
        r_est[i0] = ns;
        comp[i0] = nc;
        mag[i0] = nm;
    }

    for (s, &c) in r_est.iter_mut().zip(comp.iter()) {
        *s += c;
    }
    true
}

#[allow(
    clippy::too_many_arguments,
    reason = "Dispatches 2-stream SLP symmetric-lower EFT residual with optional fused ordinary-range check."
)]
fn sym_lower_residual_eft_2way(
    a: MatRef<'_, f64>,
    b: &[f64],
    x: &[f64],
    r_est: &mut [f64],
    mag: &mut [f64],
    comp: &mut [f64],
    check_ord: bool,
) -> Result<bool> {
    if let Some((data, ld)) = a.try_strided_col_major() {
        return Ok(with_fma(
            #[inline(always)]
            || {
                if check_ord {
                    sym_lower_residual_eft_col_major_2way_inner::<true>(
                        data, ld, b, x, r_est, mag, comp,
                    )
                } else {
                    sym_lower_residual_eft_col_major_2way_inner::<false>(
                        data, ld, b, x, r_est, mag, comp,
                    )
                }
            },
        ));
    }
    if let Some((data, ld)) = a.try_strided_row_major() {
        return Ok(with_fma(
            #[inline(always)]
            || {
                if check_ord {
                    sym_lower_residual_eft_row_major_2way_inner::<true>(
                        data, ld, b, x, r_est, mag, comp,
                    )
                } else {
                    sym_lower_residual_eft_row_major_2way_inner::<false>(
                        data, ld, b, x, r_est, mag, comp,
                    )
                }
            },
        ));
    }
    if check_ord && !lower_is_ordinary(a) {
        return Ok(false);
    }
    compensated_sym_lower_residual_eft(a, b, x, r_est, mag, comp)?;
    Ok(true)
}

/// Compute $r = b - A x$ reading strictly the lower triangle of `a` (`i >= j`), writing the
/// scaled `f64` residual vector `2^{-r_shift} r` into `residual` and returning
/// `(r_shift, equil_norm, all_zero)`.
///
/// When `try_fast` holds, evaluates all rows in one 2-stream AVX2+FMA SLP lower-triangle EFT sweep
/// using the three `n`-element scratch slices `(residual, mag_scratch, exp_buf)` and falls back
/// per-row to [`exact_residual_row`] only on uncertified rows.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal residual driver reuses the three free slices from refine_spd_solve's 5*n workspace frame."
)]
fn compute_symmetric_residual(
    a: MatRef<'_, f64>,
    b: &[f64],
    x: &[f64],
    try_fast: bool,
    row_exp: impl Fn(usize) -> i32,
    residual: &mut [f64],
    mag_scratch: &mut [f64],
    exp_buf: &mut [f64],
) -> Result<(i32, ScaledMag, bool)> {
    let ((r_shift, norm_opt, all_zero), _) = compute_symmetric_residual_checked(
        a,
        b,
        x,
        try_fast,
        false,
        true,
        &row_exp,
        residual,
        mag_scratch,
        exp_buf,
    )?;
    let equil_norm = norm_opt.unwrap_or_else(|| fast_residual_equil_norm(residual, &row_exp));
    Ok((r_shift, equil_norm, all_zero))
}

type ResidualState = (i32, Option<ScaledMag>, bool);

#[allow(
    clippy::too_many_arguments,
    reason = "Fused ordinary-range check and zero-roundtrip fast certification avoid Pass-0 scans and no-op pow2 scaling."
)]
fn compute_symmetric_residual_checked(
    a: MatRef<'_, f64>,
    b: &[f64],
    x: &[f64],
    try_fast: bool,
    check_ord: bool,
    compute_norm: bool,
    row_exp: impl Fn(usize) -> i32,
    residual: &mut [f64],
    mag_scratch: &mut [f64],
    exp_buf: &mut [f64],
) -> Result<(ResidualState, bool)> {
    let n = x.len();
    let mut used_fast = false;
    if try_fast {
        let ord_ok =
            sym_lower_residual_eft_2way(a, b, x, residual, mag_scratch, exp_buf, check_ord)?;
        if check_ord && !ord_ok {
            validate_triangle("original_a", a)?;
        } else {
            used_fast = true;
        }
    }

    // Zero-roundtrip fast path: when every row passes fast certification, every nonzero entry lies
    // in `[2^-900, 2^960]` so `r_shift == 0` is guaranteed identically — leave `residual` in place
    // with zero `ilog2_floor_pos` / `scale_by_pow2_exp` round-trips, and compute `ScaledMag` only
    // when requested by stagnation comparison.
    let steps = (n + 5) as f64;
    if used_fast && steps < 67_108_864.0 {
        let steps_sq = steps * steps;
        let mut all_fast_ok = true;
        let mut any_nonzero = false;
        for (&r, &m) in residual.iter().zip(mag_scratch.iter()) {
            if !row_fast_certified(r, m, steps_sq) {
                all_fast_ok = false;
                break;
            }
            any_nonzero |= r != 0.0;
        }
        if all_fast_ok {
            if !any_nonzero {
                return Ok(((0, Some(ScaledMag::ZERO), true), true));
            }
            let equil_norm = compute_norm.then(|| fast_residual_equil_norm(residual, &row_exp));
            return Ok(((0, equil_norm, false), true));
        }
    }

    let mut max_exp = i32::MIN;
    let mut equil_norm = ScaledMag::ZERO;
    let mut any_nonzero = false;

    for i in 0..n {
        let (mant, exp) = if let Some(pair) = used_fast
            .then(|| certify_residual_row(residual[i], mag_scratch[i], n))
            .flatten()
        {
            pair
        } else {
            exact_residual_row(a, b[i], x, i)?
        };
        residual[i] = mant;
        exp_buf[i] = f64::from(exp);
        if mant != 0.0 {
            any_nonzero = true;
            max_exp = max_exp.max(exp);
            equil_norm = equil_norm.max(ScaledMag::from_mant_exp(
                mant,
                i64::from(exp) + i64::from(row_exp(i)),
            ));
        }
    }

    if !any_nonzero {
        residual.fill(0.0);
        return Ok(((0, Some(ScaledMag::ZERO), true), used_fast));
    }

    let r_shift = if (-1000..=1000).contains(&max_exp) {
        0
    } else {
        max_exp
    };
    for (slot, &e_f64) in residual.iter_mut().zip(exp_buf.iter()) {
        if *slot != 0.0 {
            let shifted = (e_f64 as i32) - r_shift;
            *slot = if shifted < -1075 {
                0.0
            } else {
                scale_by_pow2_exp(*slot, shifted)
            };
        }
    }
    let all_zero = residual.iter().all(|&v| v == 0.0);
    Ok(((r_shift, Some(equil_norm), all_zero), used_fast))
}

/// Exact `O(n)` AM-GM trace-determinant upper bound on the iterative-refinement contraction
/// factor `rho_ub = 4 * n^2 * u * kappa_ub(M)` for an unjittered SPD matrix `M = L L^T`.
///
/// For $C_M = D_M^{-1/2} M D_M^{-1/2}$, $\operatorname{tr}(C_M) = n$ and
/// $\det(C_M) = \prod_{i=0}^{n-1} (L_{ii}^2 / M_{ii})$. By AM-GM on the $n - 1$ largest
/// eigenvalues, $\lambda_{\min}(C_M) > \det(C_M) / e$, giving
/// $\kappa_2(M) \le (\max_i M_{ii} / \min_i M_{ii}) \cdot e \cdot n \cdot \det(C_M)^{-1}$.
/// Returns `f64::INFINITY` immediately on jitter, invalid diagonals,
/// `m_ii < l_ii^2 * (1 - 64 * n * eps)`, or `log_inv_det > 20.0` (aborting by row 5 on
/// ill-conditioned matrices such as Hilbert `H_8`/`H_10`/`D H_8 D`).
#[inline]
fn am_gm_contraction_ub(
    n: usize,
    applied_jitter: f64,
    diag_pair: impl Fn(usize) -> (f64, f64),
) -> f64 {
    if applied_jitter != 0.0 || n == 0 {
        return f64::INFINITY;
    }
    let nf = n as f64;
    let slack = 1.0 - 64.0 * nf * f64::EPSILON;
    if slack <= 0.0 {
        return f64::INFINITY;
    }
    let mut min_m = f64::INFINITY;
    let mut max_m = 0.0_f64;
    let mut log_inv_det = 0.0_f64;
    for i in 0..n {
        let (m_ii, l_ii) = diag_pair(i);
        let l_sq = l_ii * l_ii;
        if !m_ii.is_finite()
            || m_ii <= 0.0
            || !l_sq.is_finite()
            || l_sq <= 0.0
            || m_ii < l_sq * slack
        {
            return f64::INFINITY;
        }
        min_m = min_m.min(m_ii);
        max_m = max_m.max(m_ii);
        log_inv_det += (m_ii / l_sq).max(1.0).ln();
        if !log_inv_det.is_finite() || log_inv_det > 20.0 {
            return f64::INFINITY;
        }
    }
    let diag_ratio = max_m / min_m;
    if !diag_ratio.is_finite() {
        return f64::INFINITY;
    }
    let kappa_ub = diag_ratio * core::f64::consts::E * nf * log_inv_det.exp();
    // IEEE-754 unit roundoff u = 0.5 * f64::EPSILON => 4 * n^2 * u = 2 * n^2 * f64::EPSILON.
    let rho_ub = 2.0 * nf * nf * f64::EPSILON * kappa_ub;
    if rho_ub.is_finite() {
        rho_ub
    } else {
        f64::INFINITY
    }
}

#[inline]
fn refined_workspace_bytes_for_dim(n: usize) -> Result<usize> {
    let elems = n.checked_mul(5).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    Workspace::bytes_for::<f64>(elems)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal shared refinement driver keeps Cholesky and EquilibratedCholesky 100% unified."
)]
fn refine_spd_solve(
    n: usize,
    label: &str,
    original_a: MatRef<'_, f64>,
    b: ColRef<'_, f64>,
    mut out: ColMut<'_, f64>,
    ws: &mut Workspace,
    rho_ub: f64,
    row_exp: impl Fn(usize) -> i32,
    mut solve_step: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<()> {
    if original_a.nrows() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{label} original_a nrows"),
            expected: n,
            actual: original_a.nrows(),
        });
    }
    if original_a.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{label} original_a ncols"),
            expected: n,
            actual: original_a.ncols(),
        });
    }
    if b.len() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{label} rhs length"),
            expected: n,
            actual: b.len(),
        });
    }
    if out.len() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{label} out length"),
            expected: n,
            actual: out.len(),
        });
    }
    n.checked_mul(n).ok_or_else(|| Error::InvalidInput {
        detail: "Cholesky matrix size overflows usize".to_owned(),
    })?;
    let ord_b = slice_is_ordinary(b.as_slice());
    // Preserve exact error precedence: validate `original_a` before reporting `b` non-finite.
    if !ord_b && b.as_slice().iter().any(|v| !v.is_finite()) {
        validate_triangle("original_a", original_a)?;
        validate_finite_slice_named("b", b.as_slice())?;
    }
    if n == 0 {
        return Ok(());
    }

    let bytes = refined_workspace_bytes_for_dim(n)?;
    let frame = ws.try_scope(bytes)?;
    let (scratch, _) = frame.try_alloc::<f64>(5 * n)?;
    let (x_curr, rest) = scratch.split_at_mut(n);
    let (x_cand, rest) = rest.split_at_mut(n);
    let (residual, rest) = rest.split_at_mut(n);
    let (delta, exp_buf) = rest.split_at_mut(n);

    if let Err(err) = solve_step(b.as_slice(), x_curr) {
        validate_triangle("original_a", original_a)?;
        return Err(err);
    }

    let mut a_validated = false;
    let mut ord_a = true;
    let mut prev_ratio = 1.0_f64;
    let mut cached_res: Option<ResidualState> = None;

    for step in 0..MAX_REFINE_STEPS {
        let (r_shift, curr_res_norm, all_zero) = match cached_res.take() {
            Some(state) => state,
            None => {
                let want_fast = ord_a && ord_b && slice_is_ordinary(x_curr);
                if !a_validated && !want_fast {
                    validate_triangle("original_a", original_a)?;
                    a_validated = true;
                    ord_a = false;
                }
                let check_ord = !a_validated && want_fast;
                let (state, used_fast) = compute_symmetric_residual_checked(
                    original_a,
                    b.as_slice(),
                    x_curr,
                    want_fast,
                    check_ord,
                    false,
                    &row_exp,
                    residual,
                    delta,
                    exp_buf,
                )?;
                if check_ord {
                    a_validated = true;
                    ord_a = used_fast;
                }
                state
            }
        };
        if all_zero {
            break;
        }

        match solve_step(residual, delta) {
            Ok(()) => {}
            Err(Error::NumericalInstability { .. }) if r_shift < 0 => {
                // The shifted residual already had negative shift and the unscaled correction
                // underflowed below binary64 subnormal resolution (`delta == 0` in `f64`).
                break;
            }
            Err(err) => return Err(err),
        }

        if r_shift != 0 {
            for d in delta.iter_mut() {
                let unscaled = scale_by_pow2_exp(*d, r_shift);
                if !unscaled.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!("{label} correction overflowed f64"),
                    });
                }
                *d = unscaled;
            }
        }

        let mut any_step = false;
        for ((cand, &curr), &d) in x_cand.iter_mut().zip(x_curr.iter()).zip(delta.iter()) {
            let updated = curr + d;
            if !updated.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("{label} update overflowed f64"),
                });
            }
            *cand = updated;
            any_step |= updated.to_bits() != curr.to_bits();
        }
        if !any_step {
            break;
        }

        let unscaled_ratio = unscaled_inf_ratio(delta, x_cand);
        let equil_ratio = weighted_inf_ratio(delta, x_cand, ord_a && ord_b, |i| -row_exp(i));
        let ratio = unscaled_ratio.max(equil_ratio);

        if ratio <= f64::EPSILON
            || (step == 0
                && rho_ub <= 0.01
                && ratio <= 4096.0 * f64::EPSILON
                && rho_ub * ratio <= f64::EPSILON)
        {
            x_curr.copy_from_slice(x_cand);
            break;
        }
        if ratio < 0.5 * prev_ratio {
            x_curr.copy_from_slice(x_cand);
            prev_ratio = ratio;
        } else {
            // Corrections stopped shrinking by at least 2x; accept `x_cand` only if it strictly
            // lowers the equilibrated exact residual norm, then terminate so rounding noise
            // cannot degrade a converged solution.
            let curr_norm =
                curr_res_norm.unwrap_or_else(|| fast_residual_equil_norm(residual, &row_exp));
            let cand_state = compute_symmetric_residual(
                original_a,
                b.as_slice(),
                x_cand,
                ord_a && ord_b && slice_is_ordinary(x_cand),
                &row_exp,
                residual,
                delta,
                exp_buf,
            )?;
            if cand_state.1.is_less_than(curr_norm) {
                x_curr.copy_from_slice(x_cand);
                cached_res = Some((cand_state.0, Some(cand_state.1), cand_state.2));
            }
            break;
        }
    }

    let _ = cached_res;
    out.as_mut_slice().copy_from_slice(x_curr);
    Ok(())
}

/// Solve $L Z = B$ in place on a column-major `n × kb` panel `z_panel` (`z_buf.len() == n * kb`)
/// using `gemm_frame` for off-diagonal updates with zero heap allocations.
fn solve_lower_panel_in_frame(
    l: MatRef<'_, f64>,
    z_buf: &mut [f64],
    n: usize,
    kb: usize,
    mut gemm_frame: WorkspaceFrame<'_>,
) -> Result<()> {
    if n == 0 || kb == 0 {
        return Ok(());
    }
    if n <= QUAD_DIAG_NB {
        for col in z_buf.chunks_exact_mut(n) {
            trsv_lower_in_place(l, col)?;
        }
        return Ok(());
    }

    let mut z1_tile = [0.0_f64; QUAD_DIAG_NB * QUAD_PANEL_COLS];
    let mut k0 = 0_usize;
    while k0 < n {
        let tb = (n - k0).min(QUAD_DIAG_NB);
        let k1 = k0 + tb;
        let l11 = l.submatrix(k0, k0, tb, tb)?;
        let tile = &mut z1_tile[..tb * kb];
        for c in 0..kb {
            let col_src = &mut z_buf[c * n + k0..c * n + k1];
            trsv_lower_in_place(l11, col_src)?;
            tile[c * tb..(c + 1) * tb].copy_from_slice(col_src);
        }
        if k1 < n {
            let z1 = MatRef::from_col_major_slice(tile, tb, kb)?;
            let z_mat = MatMut::from_col_major_slice_mut(z_buf, n, kb)?;
            let z2 = z_mat.submatrix_mut(k1, 0, n - k1, kb)?;
            let l21 = l.submatrix(k1, k0, n - k1, tb)?;
            gemm_into_with_frame(1.0, z2, -1.0, l21, z1, Par::Seq, gemm_frame.reborrow())?;
        }
        k0 = k1;
    }
    Ok(())
}

#[inline]
fn sum_sq_col(col: &[f64]) -> Result<f64> {
    if !col.iter().all(|v| v.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "Cholesky::row_quad_form_inv_into triangular solve produced non-finite values"
                .to_owned(),
        });
    }
    let sq = with_fma(
        #[inline(always)]
        || {
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let (chunks, rem) = col.as_chunks::<4>();
            for c in chunks {
                s0 = c[0].mul_add(c[0], s0);
                s1 = c[1].mul_add(c[1], s1);
                s2 = c[2].mul_add(c[2], s2);
                s3 = c[3].mul_add(c[3], s3);
            }
            let mut tail = 0.0_f64;
            for &v in rem {
                tail = v.mul_add(v, tail);
            }
            ((s0 + s1) + (s2 + s3)) + tail
        },
    );
    if !sq.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "Cholesky::row_quad_form_inv_into squared row norm overflowed f64".to_owned(),
        });
    }
    Ok(sq)
}

impl Cholesky {
    /// Minimum [`Workspace`] capacity in bytes required for [`Self::solve_refined_into`] to run
    /// with strictly `0` heap allocations from the first call.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the scratch byte count overflows `usize`.
    #[inline]
    pub fn solve_refined_workspace_bytes(&self) -> Result<usize> {
        refined_workspace_bytes_for_dim(self.dim())
    }

    /// Solve $A x = b$ into `out` with up to four iterative-refinement corrections against the
    /// lower triangle ($i \ge j$) of `original_a`.
    ///
    /// Each correction evaluates $r = b - A x$ in compensated/exact arithmetic (ignoring any
    /// unpopulated strict-upper entries of `original_a`), solves $L L^\top \delta = r$ using the
    /// stored Cholesky factor, and terminates early once the relative correction reaches machine
    /// epsilon or stops shrinking monotonically so rounding noise never degrades a converged
    /// solution. Performs `0` heap allocations when `ws` holds at least
    /// [`Self::solve_refined_workspace_bytes`] bytes, and leaves `out` untouched on any error.
    ///
    /// # Examples
    ///
    /// ```
    /// use linearspan_core::{Col, Mat, Workspace};
    /// use linearspan_dense::Cholesky;
    ///
    /// // Exact integer-scaled 8x8 Hilbert matrix (lcm(1..=15) = 360_360).
    /// let scale = 360_360.0_f64;
    /// let a = Mat::from_fn(8, 8, |i, j| scale / ((i + j + 1) as f64));
    /// let x_true = Col::from_fn(8, |_| 1.0);
    /// let b = Col::from_fn(8, |i| (0..8).map(|j| a[(i, j)]).sum());
    ///
    /// let chol = Cholesky::factor(a.as_ref())?;
    /// let mut ws = Workspace::with_capacity_bytes(chol.solve_refined_workspace_bytes()?)?;
    /// let mut x_ref = Col::zeros(8);
    /// chol.solve_refined_into(a.as_ref(), b.as_ref(), x_ref.as_mut(), &mut ws)?;
    /// for i in 0..8 {
    ///     assert!((x_ref[i] - x_true[i]).abs() < 1e-13);
    /// }
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `original_a` is not `self.dim() × self.dim()` or
    /// `b`/`out` lengths differ from `self.dim()`, [`Error::NonFiniteInput`] if `b` or the lower
    /// triangle of `original_a` contains non-finite values, [`Error::AllocationFailed`] if
    /// workspace growth fails, or [`Error::NumericalInstability`] if the initial solve or a
    /// refinement update overflows `f64::MAX`.
    pub fn solve_refined_into(
        &self,
        original_a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.dim();
        let l = self.lower_factor();
        let rho_ub = if original_a.nrows() == n && original_a.ncols() == n {
            am_gm_contraction_ub(n, 0.0, |i| (original_a[(i, i)], l[(i, i)]))
        } else {
            f64::INFINITY
        };
        refine_spd_solve(
            n,
            "Cholesky::solve_refined_into",
            original_a,
            b,
            out,
            ws,
            rho_ub,
            |i| {
                let d = original_a[(i, i)];
                if d > 0.0 && d.is_finite() {
                    -(ilog2_floor_pos(d).div_euclid(2))
                } else {
                    0
                }
            },
            |rhs, sol| self.solve_slice_trusted(rhs, sol),
        )
    }

    /// Minimum [`Workspace`] capacity in bytes required for [`Self::row_quad_form_inv_into`] to
    /// run with strictly `0` heap allocations for any row count `a.nrows()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the scratch byte count overflows `usize`.
    pub fn row_quad_form_inv_workspace_bytes(&self) -> Result<usize> {
        let n = self.dim();
        let panel_elems = n
            .checked_mul(QUAD_PANEL_COLS)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?;
        let panel_bytes = Workspace::bytes_for::<f64>(panel_elems)?;
        let gemm_bytes = if n > QUAD_DIAG_NB {
            gemm_workspace_bytes(n - QUAD_DIAG_NB, QUAD_PANEL_COLS, QUAD_DIAG_NB, Par::Seq)?
        } else {
            0
        };
        panel_bytes
            .checked_add(gemm_bytes)
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
    }

    /// Compute the row-wise inverse quadratic form
    /// $\text{out}_i = a_i^\top M^{-1} a_i = \|L^{-1} a_i\|_2^2$ (`out[i]`) for every row
    /// $a_i^\top$ of `a` (`m × n`), where $M = L L^\top$ is the factored `n × n` SPD matrix.
    ///
    /// Processes `a` in bounded row panels (`<= 64` rows) inside `ws`, avoiding any $m \times n$
    /// temporary allocation and performing strictly `0` heap allocations once `ws` holds at least
    /// [`Self::row_quad_form_inv_workspace_bytes`] bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use linearspan_core::{Mat, Workspace};
    /// use linearspan_dense::Cholesky;
    ///
    /// let m_spd = Mat::from_row_major_slice(&[4.0, 2.0, 2.0, 5.0], 2, 2)?;
    /// let a = Mat::from_row_major_slice(&[2.0, 1.0, 0.0, 4.0, -2.0, 3.0], 3, 2)?;
    /// let chol = Cholesky::factor(m_spd.as_ref())?;
    /// let mut ws = Workspace::with_capacity_bytes(chol.row_quad_form_inv_workspace_bytes()?)?;
    /// let mut diag = [0.0_f64; 3];
    /// chol.row_quad_form_inv_into(a.as_ref(), &mut diag, &mut ws)?;
    /// assert!((diag[0] - 1.0).abs() < 1e-14);
    /// # Ok::<(), linearspan_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `a.ncols() != self.dim()` or
    /// `out.len() != a.nrows()`, [`Error::NonFiniteInput`] if `a` contains non-finite values,
    /// [`Error::AllocationFailed`] if workspace growth fails (all leaving `out` untouched), or
    /// [`Error::NumericalInstability`] if a triangular panel solve or squared row norm overflows
    /// `f64::MAX`.
    pub fn row_quad_form_inv_into(
        &self,
        a: MatRef<'_, f64>,
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.dim();
        let m = a.nrows();
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "Cholesky::row_quad_form_inv_into a.ncols".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        if out.len() != m {
            return Err(Error::DimensionMismatch {
                context: "Cholesky::row_quad_form_inv_into out length".to_owned(),
                expected: m,
                actual: out.len(),
            });
        }
        validate_finite_mat_named("a", a)?;
        if m == 0 {
            return Ok(());
        }
        if n == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let total_bytes = self.row_quad_form_inv_workspace_bytes()?;
        let frame = ws.try_scope(total_bytes)?;
        let (panel_buf, mut gemm_frame) = frame.try_alloc::<f64>(n * QUAD_PANEL_COLS)?;
        let l = self.l.as_ref();

        let mut r0 = 0_usize;
        while r0 < m {
            let kb = (m - r0).min(QUAD_PANEL_COLS);
            let a_sub = a.subrows(r0, kb)?;
            let z_slice = &mut panel_buf[..n * kb];
            {
                let mut z_mat = MatMut::from_col_major_slice_mut(z_slice, n, kb)?;
                if a_sub.is_row_major() {
                    z_mat.copy_from(a_sub.transpose())?;
                } else {
                    transpose_tile_col_to_row(a_sub, z_mat.transpose_mut())?;
                }
            }
            solve_lower_panel_in_frame(l, z_slice, n, kb, gemm_frame.reborrow())?;
            for (c, slot) in out[r0..r0 + kb].iter_mut().enumerate() {
                *slot = sum_sq_col(&z_slice[c * n..(c + 1) * n])?;
            }
            r0 += kb;
        }
        Ok(())
    }
}

impl EquilibratedCholesky {
    /// Minimum [`Workspace`] capacity in bytes required for [`Self::solve_refined_into`] to run
    /// with strictly `0` heap allocations from the first call.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the scratch byte count overflows `usize`.
    #[inline]
    pub fn solve_refined_workspace_bytes(&self) -> Result<usize> {
        refined_workspace_bytes_for_dim(self.dim())
    }

    /// Solve $A x = b$ into `out` across extreme diagonal scales with up to four
    /// iterative-refinement corrections against the lower triangle ($i \ge j$) of `original_a`.
    ///
    /// Residuals $r = b - A x$ are evaluated in exact power-of-two scaled arithmetic against the
    /// unperturbed lower triangle of `original_a` (ignoring any strict-upper entries), and each
    /// correction solves $A \delta = r$ using the equilibrated Cholesky factor. When diagonal
    /// jitter was applied during factorization, the factor acts as a preconditioner refining
    /// toward $A x = b$ until corrections stagnate. Performs `0` heap allocations when `ws` holds
    /// at least [`Self::solve_refined_workspace_bytes`] bytes, and leaves `out` untouched on any
    /// error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `original_a` is not `self.dim() × self.dim()` or
    /// `b`/`out` lengths differ from `self.dim()`, [`Error::NonFiniteInput`] if `b` or the lower
    /// triangle of `original_a` contains non-finite values, [`Error::AllocationFailed`] if
    /// workspace growth fails, or [`Error::NumericalInstability`] if the initial solve or a
    /// refinement update overflows `f64::MAX` or the entire nonzero initial solution underflows.
    pub fn solve_refined_into(
        &self,
        original_a: MatRef<'_, f64>,
        b: ColRef<'_, f64>,
        out: ColMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.dim();
        let exps = self.diag_exponents();
        let lc = self.equilibrated_factor().lower_factor();
        let rho_ub = if original_a.nrows() == n && original_a.ncols() == n {
            am_gm_contraction_ub(n, self.applied_jitter(), |i| {
                let d = original_a[(i, i)];
                let c_ii = if d.is_finite() {
                    scale_by_pow2_exp(d, 2 * exps[i])
                } else {
                    d
                };
                (c_ii, lc[(i, i)])
            })
        } else {
            f64::INFINITY
        };
        refine_spd_solve(
            n,
            "EquilibratedCholesky::solve_refined_into",
            original_a,
            b,
            out,
            ws,
            rho_ub,
            |i| exps[i],
            |rhs, sol| self.solve_into(ColRef::from_slice(rhs), ColMut::from_slice_mut(sol)),
        )
    }
}

#[cfg(test)]
mod tests {
    #[cfg(test)]
    use linearspan_blas::compensated_sym_lower_residual_eft;
    use linearspan_blas::{gemm, syrk_into};
    use linearspan_core::{Col, ColMut, Error, Mat, MatRef, Par, Workspace};

    use super::{
        Cholesky, EquilibratedCholesky, certify_residual_row, compute_symmetric_residual,
        lower_is_ordinary, slice_is_ordinary,
    };
    use crate::{ColPivQr, cholesky::CholeskyJitterPolicy, scale_by_pow2_exp};

    #[test]
    fn cholesky_solve_refined_into_recovers_full_precision_on_hilbert_and_ignores_upper_nan() {
        // Exact integer-scaled 10x10 Hilbert matrix: lcm(1..=19) = 232_792_560 (< 2^53),
        // kappa_2(H_10) ~ 1.6e13, so unrefined Cholesky loses ~11-12 digits while exact solution
        // x_true = [1.0; 10] and b = A * x_true are 100% exact integers in binary64.
        let n = 10_usize;
        let scale = 232_792_560.0_f64;
        let a_sym = Mat::from_fn(n, n, |i, j| scale / ((i + j + 1) as f64));
        let b = Col::from_fn(n, |i| (0..n).map(|j| a_sym[(i, j)]).sum());

        // Poison strict upper triangle of `original_a` with NaN/Inf to verify only lower is read.
        let mut a_poisoned = a_sym.clone();
        for j in 0..n {
            for i in 0..j {
                a_poisoned[(i, j)] = if (i + j) & 1 == 0 {
                    f64::NAN
                } else {
                    f64::INFINITY
                };
            }
        }

        let chol = Cholesky::factor(a_poisoned.as_ref()).unwrap();
        let unrefined = chol.solve(b.as_ref()).unwrap();
        let unrefined_err = unrefined
            .as_slice()
            .iter()
            .map(|&v| (v - 1.0).abs())
            .fold(0.0_f64, f64::max);

        let budget = chol.solve_refined_workspace_bytes().unwrap();
        let mut ws = Workspace::with_capacity_bytes(budget).unwrap();
        let cap_before = ws.capacity_bytes();
        let mut refined = Col::from_fn(n, |_| -999.0);
        chol.solve_refined_into(a_poisoned.as_ref(), b.as_ref(), refined.as_mut(), &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap_before);

        let refined_err = refined
            .as_slice()
            .iter()
            .map(|&v| (v - 1.0).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            unrefined_err > 1e-6,
            "expected Hilbert-10 unrefined error > 1e-6, got {unrefined_err:e}"
        );
        assert!(
            refined_err < 1e-13 && refined_err < 1e-6 * unrefined_err,
            "unrefined_err={unrefined_err:e}, refined_err={refined_err:e}"
        );

        // Zero RHS converges immediately with zero workspace growth.
        let zero_b = Col::zeros(n);
        chol.solve_refined_into(
            a_poisoned.as_ref(),
            zero_b.as_ref(),
            refined.as_mut(),
            &mut ws,
        )
        .unwrap();
        assert!(refined.as_slice().iter().all(|&v| v == 0.0));
        assert_eq!(ws.capacity_bytes(), cap_before);
    }

    #[test]
    fn equilibrated_cholesky_solve_refined_into_handles_extreme_scales_and_hilbert() {
        // 1. Exact diagonal extreme-scale matrix `diag(2^-400, 1.0, 2^400)`.
        let mut a_diag = Mat::<f64>::zeros(3, 3);
        a_diag[(0, 0)] = scale_by_pow2_exp(1.0, -400);
        a_diag[(1, 1)] = 1.0;
        a_diag[(2, 2)] = scale_by_pow2_exp(1.0, 400);
        let eq_diag = EquilibratedCholesky::factor(a_diag.as_ref()).unwrap();
        let b_diag = Col::from_slice(&[
            scale_by_pow2_exp(3.5, -200),
            -2.25,
            scale_by_pow2_exp(7.0, 200),
        ]);
        let mut ws_diag =
            Workspace::with_capacity_bytes(eq_diag.solve_refined_workspace_bytes().unwrap())
                .unwrap();
        let mut out_diag = Col::zeros(3);
        eq_diag
            .solve_refined_into(
                a_diag.as_ref(),
                b_diag.as_ref(),
                out_diag.as_mut(),
                &mut ws_diag,
            )
            .unwrap();
        assert_eq!(out_diag[0], scale_by_pow2_exp(3.5, 200));
        assert_eq!(out_diag[1], -2.25);
        assert_eq!(out_diag[2], scale_by_pow2_exp(7.0, -200));

        // 2. Coupled ill-conditioned extreme-scale matrix `A = D * (360_360 * H_8) * D`
        //    with `D = diag(2^-200, ..., 2^200)` (entries of `A` span `2^-400` to `2^400`!)
        //    and solution `x_true[i] = D_ii^-1` (`2^200` down to `2^-200`), so every component
        //    must be refined across a 400-bit dynamic range!
        let n = 8_usize;
        let s8 = 360_360.0_f64;
        let exps = [-200_i32, -143, -86, -29, 29, 86, 143, 200];
        let a_eq = Mat::from_fn(n, n, |i, j| {
            scale_by_pow2_exp(s8 / ((i + j + 1) as f64), exps[i] + exps[j])
        });
        let x_true = Col::from_fn(n, |i| scale_by_pow2_exp(1.0, -exps[i]));
        // `A_{ij} * x_true_j = (s8 / (i+j+1)) * 2^{exps[i]}` is an exact integer scaled by 2^{exps[i]}!
        let b_eq = Col::from_fn(n, |i| {
            let row_int_sum: f64 = (0..n).map(|j| s8 / ((i + j + 1) as f64)).sum();
            scale_by_pow2_exp(row_int_sum, exps[i])
        });

        let eq = EquilibratedCholesky::factor(a_eq.as_ref()).unwrap();
        let unrefined = eq.solve(b_eq.as_ref()).unwrap();
        let max_rel_unrefined = (0..n)
            .map(|i| ((unrefined[i] - x_true[i]) / x_true[i]).abs())
            .fold(0.0_f64, f64::max);

        let budget = eq.solve_refined_workspace_bytes().unwrap();
        let mut ws = Workspace::with_capacity_bytes(budget).unwrap();
        let cap_before = ws.capacity_bytes();
        let mut refined = Col::zeros(n);
        eq.solve_refined_into(a_eq.as_ref(), b_eq.as_ref(), refined.as_mut(), &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap_before);

        let max_rel_refined = (0..n)
            .map(|i| ((refined[i] - x_true[i]) / x_true[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_rel_unrefined > 1e-11,
            "expected unrefined error > 1e-11, got {max_rel_unrefined:e}"
        );
        assert!(
            max_rel_refined < 1e-14 && max_rel_refined < 1e-4 * max_rel_unrefined,
            "unrefined={max_rel_unrefined:e}, refined={max_rel_refined:e}"
        );

        // 3. Jittered preconditioner (`applied_jitter() > 0`) refining against a nearby SPD
        //    matrix (`||I - M^-1 A_true|| ~ 0.006 < 1`) removes the `O(jitter)` diagonal bias.
        let off = 1.0 + 1e-7;
        let a_indef = Mat::from_row_major_slice(&[1.0, off, off, 1.0], 2, 2).unwrap();
        let diag_true = 1.000_100_5;
        let a_true = Mat::from_row_major_slice(&[diag_true, off, off, diag_true], 2, 2).unwrap();
        let policy = CholeskyJitterPolicy::AdaptiveRelative {
            initial_jitter: 1e-4,
            growth: 10.0,
            max_retries: 4,
        };
        let eq_jit = EquilibratedCholesky::factor_with_policy(a_indef.as_ref(), policy).unwrap();
        assert!(eq_jit.applied_jitter() > 0.0);
        // Exact solution of `a_true * x = [diag_true - off, off - diag_true]` is `[1.0, -1.0]`.
        let b_jit = Col::from_slice(&[diag_true - off, off - diag_true]);
        let unrefined_jit = eq_jit.solve(b_jit.as_ref()).unwrap();
        let mut refined_jit = Col::zeros(2);
        eq_jit
            .solve_refined_into(
                a_true.as_ref(),
                b_jit.as_ref(),
                refined_jit.as_mut(),
                &mut ws,
            )
            .unwrap();
        let err_unref_jit = (unrefined_jit[0] - 1.0)
            .abs()
            .max((unrefined_jit[1] + 1.0).abs());
        let err_ref_jit = (refined_jit[0] - 1.0)
            .abs()
            .max((refined_jit[1] + 1.0).abs());
        assert!(err_unref_jit > 1e-3);
        assert!(err_ref_jit < 1e-10);
        assert_eq!(ws.capacity_bytes(), cap_before);
    }

    #[test]
    fn row_quad_form_inv_into_matches_col_piv_qr_hat_diag_and_explicit_inverse_across_layouts() {
        // 1. Tall `m x p` (`200 x 5` normal, `40 x 5` under Miri) Gram matrix `M = X^T X`:
        //    `diag(X (X^T X)^-1 X^T)` equals `ColPivQr::hat_diag` to < 1e-12 across multiple
        //    64-row panels without allocating an `m x p` scratch buffer.
        let m = if cfg!(miri) { 40 } else { 200 };
        let p = 5_usize;
        let x_col = Mat::from_fn(m, p, |i, j| {
            let t = ((i + 1) as f64) / (m as f64);
            let osc = (((i * 7 + j * 13 + 5) % 19) as f64 - 9.0) * 0.05;
            t.powi(j as i32) + osc
        });
        let mut xtx = Mat::<f64>::zeros(p, p);
        let mut ws_gram = Workspace::new();
        syrk_into(
            0.0,
            xtx.as_mut(),
            1.0,
            x_col.as_ref().transpose(),
            Par::Seq,
            &mut ws_gram,
        )
        .unwrap();

        let chol_xtx = Cholesky::factor(xtx.as_ref()).unwrap();
        let qr = ColPivQr::factor(x_col.as_ref()).unwrap();
        let want_hat = qr.hat_diag().unwrap();

        let budget = chol_xtx.row_quad_form_inv_workspace_bytes().unwrap();
        let mut ws = Workspace::with_capacity_bytes(budget).unwrap();
        let cap_before = ws.capacity_bytes();

        let mut got_col = vec![-1.0_f64; m];
        chol_xtx
            .row_quad_form_inv_into(x_col.as_ref(), &mut got_col, &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap_before);

        let x_row = x_col.to_row_major();
        let mut got_row = vec![-1.0_f64; m];
        chol_xtx
            .row_quad_form_inv_into(x_row.as_ref(), &mut got_row, &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap_before);

        for i in 0..m {
            assert!(got_col[i] >= 0.0);
            assert!(
                (got_col[i] - want_hat[i]).abs() < 1e-12,
                "row {i}: got={}, want={}",
                got_col[i],
                want_hat[i]
            );
            assert!(
                (got_row[i] - got_col[i]).abs() <= 4.0 * f64::EPSILON,
                "row {i}: row_major={}, col_major={}",
                got_row[i],
                got_col[i]
            );
        }

        // 2. Arbitrary non-Gram SPD `M` with `n > QUAD_DIAG_NB` (`n = 40`, `n = 20` under Miri)
        //    to exercise blocked `solve_lower_panel_in_frame` + `gemm_into_with_frame`, plus
        //    strided submatrix views and `m = 0` empty rows.
        let n_big = if cfg!(miri) { 20 } else { 40 };
        let m_rows = if cfg!(miri) { 19 } else { 71 };
        let b_gen = Mat::from_fn(n_big, n_big, |i, j| {
            (((i * 11 + j * 5 + 3) % 23) as f64 - 11.0) * 0.08
        });
        let mut m_spd = gemm(b_gen.as_ref(), b_gen.as_ref().transpose(), Par::Seq).unwrap();
        for i in 0..n_big {
            m_spd[(i, i)] += 4.0;
        }
        let chol_big = Cholesky::factor(m_spd.as_ref()).unwrap();
        let m_inv = chol_big.inverse().unwrap();

        let a_parent = Mat::from_fn(m_rows + 4, n_big + 3, |i, j| {
            (((i * 17 + j * 9 + 1) % 31) as f64 - 15.0) * 0.25
        });
        let a_strided = a_parent.as_ref().submatrix(2, 1, m_rows, n_big).unwrap();

        let mut ws_big =
            Workspace::with_capacity_bytes(chol_big.row_quad_form_inv_workspace_bytes().unwrap())
                .unwrap();
        let big_cap = ws_big.capacity_bytes();
        let mut got_big = vec![-1.0_f64; m_rows];
        chol_big
            .row_quad_form_inv_into(a_strided, &mut got_big, &mut ws_big)
            .unwrap();
        assert_eq!(ws_big.capacity_bytes(), big_cap);

        for r in 0..m_rows {
            let mut explicit = 0.0_f64;
            for p_idx in 0..n_big {
                let mut acc = 0.0_f64;
                for q_idx in 0..n_big {
                    acc += m_inv[(p_idx, q_idx)] * a_strided[(r, q_idx)];
                }
                explicit += a_strided[(r, p_idx)] * acc;
            }
            let tol = 1e-12 * explicit.abs().max(1.0);
            assert!(
                (got_big[r] - explicit).abs() <= tol,
                "row {r}: got={}, explicit={}",
                got_big[r],
                explicit
            );
        }

        // Empty `m = 0` is a clean zero-allocation no-op.
        let a_empty = a_strided.subrows(0, 0).unwrap();
        chol_big
            .row_quad_form_inv_into(a_empty, &mut [], &mut ws_big)
            .unwrap();
        assert_eq!(ws_big.capacity_bytes(), big_cap);
    }

    #[test]
    fn refine_and_row_quad_form_fail_closed_preserving_outputs() {
        let m_spd = Mat::from_row_major_slice(&[4.0, 1.0, 1.0, 3.0], 2, 2).unwrap();
        let chol = Cholesky::factor(m_spd.as_ref()).unwrap();
        let eq = EquilibratedCholesky::factor(m_spd.as_ref()).unwrap();
        let mut ws = Workspace::new();

        let sentinel = [42.0_f64, -17.0];
        let mut out = sentinel;

        // Dimension mismatches on `solve_refined_into`.
        let bad_a_rows = Mat::<f64>::zeros(3, 2);
        let bad_a_cols = Mat::<f64>::zeros(2, 3);
        let b2 = Col::from_slice(&[1.0, 2.0]);
        let b3 = Col::from_slice(&[1.0, 2.0, 3.0]);

        for bad_a in [bad_a_rows.as_ref(), bad_a_cols.as_ref()] {
            assert!(matches!(
                chol.solve_refined_into(
                    bad_a,
                    b2.as_ref(),
                    ColMut::from_slice_mut(&mut out),
                    &mut ws
                ),
                Err(Error::DimensionMismatch { .. })
            ));
            assert_eq!(out, sentinel);
            assert!(matches!(
                eq.solve_refined_into(
                    bad_a,
                    b2.as_ref(),
                    ColMut::from_slice_mut(&mut out),
                    &mut ws
                ),
                Err(Error::DimensionMismatch { .. })
            ));
            assert_eq!(out, sentinel);
        }

        assert!(matches!(
            chol.solve_refined_into(
                m_spd.as_ref(),
                b3.as_ref(),
                ColMut::from_slice_mut(&mut out),
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(out, sentinel);

        let mut out1 = [99.0_f64];
        assert!(matches!(
            eq.solve_refined_into(
                m_spd.as_ref(),
                b2.as_ref(),
                ColMut::from_slice_mut(&mut out1),
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(out1, [99.0]);

        // Non-finite lower triangle of `original_a` and non-finite `b`.
        let mut nan_lower = m_spd.clone();
        nan_lower[(1, 0)] = f64::NAN;
        assert!(matches!(
            chol.solve_refined_into(
                nan_lower.as_ref(),
                b2.as_ref(),
                ColMut::from_slice_mut(&mut out),
                &mut ws,
            ),
            Err(Error::NonFiniteInput { ref name, .. }) if name == "original_a"
        ));
        assert_eq!(out, sentinel);

        let nan_b = Col::from_slice(&[1.0, f64::NEG_INFINITY]);
        assert!(matches!(
            eq.solve_refined_into(
                m_spd.as_ref(),
                nan_b.as_ref(),
                ColMut::from_slice_mut(&mut out),
                &mut ws,
            ),
            Err(Error::NonFiniteInput { ref name, index: 1 }) if name == "b"
        ));
        assert_eq!(out, sentinel);

        // Overflowing initial solve (`1e-300 * x = f64::MAX`) fails closed leaving `out` intact.
        let tiny_spd = Mat::from_row_major_slice(&[1e-300], 1, 1).unwrap();
        let chol_tiny = Cholesky::factor(tiny_spd.as_ref()).unwrap();
        let huge_b = Col::from_slice(&[f64::MAX]);
        let mut out_tiny = [77.0_f64];
        assert!(matches!(
            chol_tiny.solve_refined_into(
                tiny_spd.as_ref(),
                huge_b.as_ref(),
                ColMut::from_slice_mut(&mut out_tiny),
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out_tiny, [77.0]);

        // `row_quad_form_inv_into` validation & overflow checks.
        let a_good = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let a_bad_cols = Mat::<f64>::zeros(2, 3);
        assert!(matches!(
            chol.row_quad_form_inv_into(a_bad_cols.as_ref(), &mut out, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(out, sentinel);

        assert!(matches!(
            chol.row_quad_form_inv_into(a_good.as_ref(), &mut out1, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(out1, [99.0]);

        let mut a_nan = a_good.clone();
        a_nan[(1, 1)] = f64::NAN;
        assert!(matches!(
            chol.row_quad_form_inv_into(a_nan.as_ref(), &mut out, &mut ws),
            Err(Error::NonFiniteInput { ref name, .. }) if name == "a"
        ));
        assert_eq!(out, sentinel);

        // Squared row norm overflow (`||L^-1 a_i||_2^2 > f64::MAX`) returns NumericalInstability.
        let a_huge = Mat::from_row_major_slice(&[1e100], 1, 1).unwrap();
        assert!(matches!(
            chol_tiny.row_quad_form_inv_into(a_huge.as_ref(), &mut out_tiny, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn selective_per_row_fallback_mixes_avx2_eft_and_exact_triple_sum_across_layouts() {
        // Unaligned 4-lane dimension (`n = 17`, `17 % 4 == 1`) with ordinary entries
        // (`try_fast == true`) and strict-upper NaN/Inf poisoning across ColMajor, RowMajor,
        // and non-unit strided views:
        // - Row 5 cancels `2^200 - 2^200 + 1.0 - 1.0 - 2^-120` -> `Dot2` collapses `r_est[5]` to
        //   `0.0` with `mag[5] > 2^201`, failing certification and selectively replaying
        //   `scaled_triple_sum` to recover exact `-2^-120`.
        // - Row 11 cancels `-2^100 - 2^100 + 2^101 + 2^40 + 2^-20 - 2^40 + 2^10` across lane 0
        //   (`j = 0, 4, 8`) so `Dot2` yields nonzero `1024.0` (losing `2^-20` in `c`), failing
        //   `(steps^2 * mag <= 2^84 * |r_est|)` and selectively replaying `scaled_triple_sum` to
        //   recover exact `1024.0 + 2^-20` to `0` ULPs!
        // - All remaining 15 rows are normal ~O(1) residuals certified directly from the single
        //   AVX2+FMA `compensated_sym_lower_residual_eft` pass (`certify_residual_row.is_some()`).
        let n = 17_usize;
        let p2 = |e: i32| scale_by_pow2_exp(1.0, e);
        let nan_payload = f64::from_bits(f64::NAN.to_bits() | 0x5a5a);

        let mut a_sym = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            a_sym[(i, i)] = 16.0 + (i as f64);
        }
        for &(idx, diag) in &[
            (0_usize, p2(102)),
            (4, p2(102)),
            (5, p2(200)),
            (6, p2(102)),
            (8, p2(102)),
            (9, p2(102)),
            (10, p2(102)),
            (11, p2(100)),
        ] {
            a_sym[(idx, idx)] = diag;
        }
        let mut set_sym = |r: usize, c: usize, val: f64| {
            a_sym[(r, c)] = val;
            a_sym[(c, r)] = val;
        };
        // Row 5 couplings (`j = 3, 5, 6, 7`):
        // `-a[5,3]*x[3] - a[5,5]*x[5] - a[6,5]*x[6] - a[7,5]*x[7] + b[5]`
        // `= +1.0 - 2^200 - 2^-120 - 1.0 + 2^200 = -2^-120`.
        set_sym(5, 3, -1.0);
        set_sym(6, 5, p2(-30));
        set_sym(7, 5, 1.0);

        // Row 11 couplings (`j = 0, 4, 8` hit lane 0 in both col-major & row-major before `j = 9, 10`):
        // `-a[11,0] - a[11,4] - a[11,8] - a[11,9] - a[11,10] - a[11,11] + b[11]`
        // `= -2^100 + 2^40 + 2^-20 - 2^40 + 2^10 - 2^100 + 2^101 = 2^10 + 2^-20`.
        set_sym(11, 0, p2(100));
        set_sym(11, 4, -p2(40));
        set_sym(11, 8, -p2(-20));
        set_sym(11, 9, p2(40));
        set_sym(11, 10, -p2(10));

        let mut x = vec![1.0_f64; n];
        x[6] = p2(-90);

        // Build `b` so normal rows have low-cancellation residuals (`0.5 * ax_i + (i + 1) * 0.25`),
        // while row 5 has exact residual `-2^-120` and row 11 has exact residual `1024.0 + 2^-20`.
        let mut b = vec![0.0_f64; n];
        for i in 0..n {
            if i == 5 {
                b[i] = p2(200);
            } else if i == 11 {
                b[i] = p2(101);
            } else {
                let ax_i: f64 = (0..n).map(|j| a_sym[(i, j)] * x[j]).sum();
                b[i] = 1.5 * ax_i + ((i + 1) as f64) * 0.25;
            }
        }
        assert!(slice_is_ordinary(&x));
        assert!(slice_is_ordinary(&b));

        // Poison strict upper triangle (`i < j`) with NaN and ±Inf.
        let mut a_cm = a_sym.clone();
        for j in 0..n {
            for i in 0..j {
                a_cm[(i, j)] = match (i + j) % 3 {
                    0 => nan_payload,
                    1 => f64::INFINITY,
                    _ => f64::NEG_INFINITY,
                };
            }
        }
        let a_rm = a_cm.to_row_major();
        let mut pad = vec![nan_payload; (2 * n + 3) * (2 * n + 5)];
        for j in 0..n {
            for i in j..n {
                pad[(2 * j + 1) * (2 * n + 5) + (2 * i + 1)] = a_cm[(i, j)];
            }
        }
        let a_st =
            MatRef::from_strided_slice(&pad[(2 * n + 6)..], n, n, 2, 2 * (2 * n + 5)).unwrap();

        let want_row5 = -p2(-120);
        let want_row11 = p2(10) + p2(-20);
        assert_ne!(want_row11, p2(10));

        for (label, view) in [
            ("col_major", a_cm.as_ref()),
            ("row_major", a_rm.as_ref()),
            ("strided", a_st),
        ] {
            assert!(lower_is_ordinary(view), "{label}");
            let mut r_est = vec![f64::NAN; n];
            let mut mag = vec![f64::NAN; n];
            let mut comp = vec![f64::NAN; n];
            compensated_sym_lower_residual_eft(view, &b, &x, &mut r_est, &mut mag, &mut comp)
                .unwrap();

            // `Dot2` loses `-2^-120` on row 5 (`r_est == 0`) and `2^-20` on row 11 (`r_est == 1024`),
            // and `certify_residual_row` selectively rejects ONLY rows 5 & 11 while certifying all
            // 15 normal rows!
            assert_eq!(r_est[5], 0.0, "{label} row 5 Dot2 cancellation");
            assert_eq!(r_est[11], p2(10), "{label} row 11 Dot2 low-limb loss");
            assert!(certify_residual_row(r_est[5], mag[5], n).is_none());
            assert!(certify_residual_row(r_est[11], mag[11], n).is_none());
            for i in 0..n {
                if i != 5 && i != 11 {
                    assert!(
                        certify_residual_row(r_est[i], mag[i], n).is_some(),
                        "{label} normal row {i} must certify without exact fallback"
                    );
                }
            }

            let mut residual = vec![f64::NAN; n];
            let mut scratch_d = vec![f64::NAN; n];
            let mut exp_buf = vec![f64::NAN; n];
            let (r_shift, _, all_zero) = compute_symmetric_residual(
                view,
                &b,
                &x,
                true,
                |_| 0,
                &mut residual,
                &mut scratch_d,
                &mut exp_buf,
            )
            .unwrap();
            assert_eq!(r_shift, 0, "{label}");
            assert!(!all_zero, "{label}");
            assert_eq!(residual[5].to_bits(), want_row5.to_bits(), "{label} row 5");
            assert_eq!(
                residual[11].to_bits(),
                want_row11.to_bits(),
                "{label} row 11"
            );
            for i in 0..n {
                if i != 5 && i != 11 {
                    let (m_ex, e_ex) = super::exact_residual_row(view, b[i], &x, i).unwrap();
                    let want = scale_by_pow2_exp(m_ex, e_ex);
                    assert!(
                        (residual[i] - want).abs() <= 4.0 * f64::EPSILON * want.abs().max(1.0),
                        "{label} row {i}: got={}, want={want}",
                        residual[i]
                    );
                }
            }
        }

        // End-to-end `Cholesky::solve_refined_into` and `EquilibratedCholesky::solve_refined_into`
        // on the same mixed-scale/cancellation poisoned SPD matrix across ColMajor and RowMajor.
        let b_solve = Col::from_fn(n, |i| (0..n).map(|j| a_sym[(i, j)] * x[j]).sum());
        let chol = Cholesky::factor(a_cm.as_ref()).unwrap();
        let eq = EquilibratedCholesky::factor(a_cm.as_ref()).unwrap();
        let mut ws =
            Workspace::with_capacity_bytes(chol.solve_refined_workspace_bytes().unwrap()).unwrap();
        for view in [a_cm.as_ref(), a_rm.as_ref()] {
            let mut sol_c = Col::zeros(n);
            let mut sol_e = Col::zeros(n);
            chol.solve_refined_into(view, b_solve.as_ref(), sol_c.as_mut(), &mut ws)
                .unwrap();
            eq.solve_refined_into(view, b_solve.as_ref(), sol_e.as_mut(), &mut ws)
                .unwrap();
            for i in 0..n {
                assert!(
                    ((sol_c[i] - x[i]) / x[i]).abs() <= 1e-13,
                    "Cholesky mixed row {i}: got={:e}, want={:e}",
                    sol_c[i],
                    x[i]
                );
                assert!(
                    ((sol_e[i] - x[i]) / x[i]).abs() <= 1e-13,
                    "EquilChol mixed row {i}: got={:e}, want={:e}",
                    sol_e[i],
                    x[i]
                );
            }
        }
    }

    #[test]
    fn hilbert_h10_and_1e300_scaling_parity_across_col_and_row_major_with_upper_nan() {
        // 1. Hilbert H10 with alternating exact solution across ColMajor and RowMajor poisoned views.
        let n = 10_usize;
        let h_scale = 232_792_560.0_f64;
        let x_true = [1.0, -2.0, 3.0, -1.0, 2.0, -3.0, 1.0, 0.5, -0.5, 1.0];
        let h_full = Mat::from_fn(n, n, |i, j| h_scale / ((i + j + 1) as f64));
        let b_h = Col::from_fn(n, |i| (0..n).map(|j| h_full[(i, j)] * x_true[j]).sum());
        let h_cm = Mat::from_fn(n, n, |i, j| {
            if i < j {
                if (i + j) & 1 == 0 {
                    f64::NAN
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                h_full[(i, j)]
            }
        });
        let h_rm = h_cm.to_row_major();

        let chol_h = Cholesky::factor(h_cm.as_ref()).unwrap();
        let eq_h = EquilibratedCholesky::factor(h_cm.as_ref()).unwrap();
        let mut ws =
            Workspace::with_capacity_bytes(chol_h.solve_refined_workspace_bytes().unwrap())
                .unwrap();
        let cap = ws.capacity_bytes();

        let mut x_chol_cm = Col::zeros(n);
        let mut x_chol_rm = Col::zeros(n);
        let mut x_eq_cm = Col::zeros(n);
        let mut x_eq_rm = Col::zeros(n);
        chol_h
            .solve_refined_into(h_cm.as_ref(), b_h.as_ref(), x_chol_cm.as_mut(), &mut ws)
            .unwrap();
        chol_h
            .solve_refined_into(h_rm.as_ref(), b_h.as_ref(), x_chol_rm.as_mut(), &mut ws)
            .unwrap();
        eq_h.solve_refined_into(h_cm.as_ref(), b_h.as_ref(), x_eq_cm.as_mut(), &mut ws)
            .unwrap();
        eq_h.solve_refined_into(h_rm.as_ref(), b_h.as_ref(), x_eq_rm.as_mut(), &mut ws)
            .unwrap();
        assert_eq!(ws.capacity_bytes(), cap);

        for i in 0..n {
            assert_eq!(x_chol_cm[i].to_bits(), x_chol_rm[i].to_bits());
            assert_eq!(x_eq_cm[i].to_bits(), x_eq_rm[i].to_bits());
            assert!(
                (x_chol_cm[i] - x_true[i]).abs() <= 1e-13 * x_true[i].abs(),
                "H10 Cholesky[{i}]: got={}, want={}",
                x_chol_cm[i],
                x_true[i]
            );
            assert!(
                (x_eq_cm[i] - x_true[i]).abs() <= 1e-13 * x_true[i].abs(),
                "H10 EquilibratedCholesky[{i}]: got={}, want={}",
                x_eq_cm[i],
                x_true[i]
            );
        }

        // 2. Uniform extreme `1e-300` and `1e300` SPD scaling on both `Cholesky` and
        //    `EquilibratedCholesky`, plus coupled `1e-300..1e300` diagonal grading on
        //    `EquilibratedCholesky`, all with strict-upper NaN/Inf across ColMajor & RowMajor.
        let m = 9_usize; // unaligned 4-lane tail (`9 % 4 == 1`)
        let base_spd = Mat::from_fn(m, m, |i, j| {
            if i == j {
                5.0 + (i as f64) * 0.25
            } else {
                0.35 / (1.0 + i.abs_diff(j) as f64)
            }
        });
        let x_want = [1.0, -0.5, 2.0, -1.5, 0.75, -1.25, 0.5, -2.0, 1.5];

        for scale in [1e-300_f64, 1e300_f64] {
            let a_full = Mat::from_fn(m, m, |i, j| base_spd[(i, j)] * scale);
            let b_scaled = Col::from_fn(m, |i| (0..m).map(|j| a_full[(i, j)] * x_want[j]).sum());
            let a_cm = Mat::from_fn(m, m, |i, j| if i < j { f64::NAN } else { a_full[(i, j)] });
            let a_rm = a_cm.to_row_major();

            let chol_s = Cholesky::factor(a_cm.as_ref()).unwrap();
            let eq_s = EquilibratedCholesky::factor(a_cm.as_ref()).unwrap();
            let mut ws_s =
                Workspace::with_capacity_bytes(chol_s.solve_refined_workspace_bytes().unwrap())
                    .unwrap();
            let cap_s = ws_s.capacity_bytes();

            for view in [a_cm.as_ref(), a_rm.as_ref()] {
                let mut out_c = Col::zeros(m);
                let mut out_e = Col::zeros(m);
                chol_s
                    .solve_refined_into(view, b_scaled.as_ref(), out_c.as_mut(), &mut ws_s)
                    .unwrap();
                eq_s.solve_refined_into(view, b_scaled.as_ref(), out_e.as_mut(), &mut ws_s)
                    .unwrap();
                assert_eq!(ws_s.capacity_bytes(), cap_s);
                for i in 0..m {
                    assert!(
                        (out_c[i] - x_want[i]).abs() <= 1e-13 * x_want[i].abs(),
                        "Cholesky scale={scale:e} idx={i}: got={}, want={}",
                        out_c[i],
                        x_want[i]
                    );
                    assert!(
                        (out_e[i] - x_want[i]).abs() <= 1e-13 * x_want[i].abs(),
                        "EquilChol scale={scale:e} idx={i}: got={}, want={}",
                        out_e[i],
                        x_want[i]
                    );
                }
            }
        }

        // Coupled `1e-300..1e300` (`D_i` from `2^-498 ~ 1.2e-150` to `2^498 ~ 8.2e149`, so `A_{ij}`
        // spans `~1.5e-300` to `~6.7e299`) across ColMajor and RowMajor poisoned views.
        let d_exps = [-498_i32, -374, -249, -125, 0, 125, 249, 374, 498];
        let a_coupled_full = Mat::from_fn(m, m, |i, j| {
            scale_by_pow2_exp(base_spd[(i, j)], d_exps[i] + d_exps[j])
        });
        let x_coupled_true = Col::from_fn(m, |i| scale_by_pow2_exp(x_want[i], -d_exps[i]));
        let b_coupled = Col::from_fn(m, |i| {
            let unscaled_row: f64 = (0..m).map(|j| base_spd[(i, j)] * x_want[j]).sum();
            scale_by_pow2_exp(unscaled_row, d_exps[i])
        });
        let a_coupled_cm = Mat::from_fn(m, m, |i, j| {
            if i < j {
                f64::INFINITY
            } else {
                a_coupled_full[(i, j)]
            }
        });
        let a_coupled_rm = a_coupled_cm.to_row_major();
        let eq_coupled = EquilibratedCholesky::factor(a_coupled_cm.as_ref()).unwrap();
        let mut ws_c =
            Workspace::with_capacity_bytes(eq_coupled.solve_refined_workspace_bytes().unwrap())
                .unwrap();
        let cap_c = ws_c.capacity_bytes();
        let mut sol_cm = Col::zeros(m);
        let mut sol_rm = Col::zeros(m);
        eq_coupled
            .solve_refined_into(
                a_coupled_cm.as_ref(),
                b_coupled.as_ref(),
                sol_cm.as_mut(),
                &mut ws_c,
            )
            .unwrap();
        eq_coupled
            .solve_refined_into(
                a_coupled_rm.as_ref(),
                b_coupled.as_ref(),
                sol_rm.as_mut(),
                &mut ws_c,
            )
            .unwrap();
        assert_eq!(ws_c.capacity_bytes(), cap_c);
        for i in 0..m {
            assert_eq!(sol_cm[i].to_bits(), sol_rm[i].to_bits());
            assert!(
                ((sol_cm[i] - x_coupled_true[i]) / x_coupled_true[i]).abs() <= 1e-13,
                "coupled 1e-300..1e300 idx={i}: got={:e}, want={:e}",
                sol_cm[i],
                x_coupled_true[i]
            );
        }
    }
}
