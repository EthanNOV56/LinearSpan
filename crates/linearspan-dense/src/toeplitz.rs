//! Symmetric positive-definite Toeplitz linear solvers via $O(n^2)$ Durbin and Levinson
//! recursions (Golub & Van Loan §4.7).
//!
//! - [`solve_symmetric_toeplitz`] and [`solve_symmetric_toeplitz_into`] solve $T x = b$ for a
//!   general right-hand side $b \in \mathbb{R}^n$, where $T_{i, j} = \text{first\_col}[|i - j|]$.
//! - [`durbin_toeplitz_into`] solves the structured sub-system
//!   $T_p x = [r_1, \dots, r_p]^\top$ given $\text{first\_col} = [r_0, r_1, \dots, r_p]$,
//!   optionally recording the $p$ reflection scalars $k_1, \dots, k_p \in (-1, 1)$ and returning
//!   the positive Schur complement residual $e_p = r_0 \prod_{m=1}^p (1 - k_m^2)$.
//!
//! All `*_into` entry points perform strictly `0` heap allocations when called with a
//! pre-allocated [`Workspace`] sized via [`symmetric_toeplitz_workspace_bytes`] or
//! [`durbin_toeplitz_workspace_bytes`], equilibrate inputs by exact powers of two across the full
//! finite `f64` range, maintain forward and tail-aligned reversed reflection vectors in place for
//! unit-stride vectorized FMA updates, certify inner-product conditioning with automatic fallback
//! to compensated `Dot2` and exact multi-limb accumulation, and leave caller output buffers
//! unmodified on any error.

use linearspan_blas::blas1::with_fma;
use linearspan_core::exact::scaled_triple_sum;
use linearspan_core::{Col, Error, Result, Workspace, validate_finite_slice_named};

use crate::{ilog2_floor_pos, scale_by_pow2_exp};

/// Minimum positive product bound for uncompensated FMA inner products (`2^-900`), keeping every
/// intermediate product well above the subnormal grid (`2^-1022`).
const SAFE_DOT_MIN: f64 = f64::from_bits((1023 - 900) << 52);

/// Maximum product/sum bound for uncompensated FMA inner products (`2^900`), leaving `> 120`
/// binades of headroom below `f64::MAX`.
const SAFE_DOT_MAX: f64 = f64::from_bits((1023 + 900) << 52);

/// Maximum certified amplification `(steps * dot_bound) / (e_prev - |alpha_m|)` on the fast
/// 16-way Durbin inner product (`2^12 = 4096`, bounding single-step reflection and Schur-complement
/// relative error below `4096 * 2^-53 = 2^-41 ≈ 4.5e-13`).
const DURBIN_FAST_COND_LIMIT: f64 = 4096.0;

/// Maximum certified amplification `(steps * dot_bound * (1 + ||x||_1)) / (e_m * u_scale)` on the
/// fast 16-way Levinson inner product (`2^16 = 65536`, bounding single-step solution relative
/// perturbation below `65536 * 2^-53 = 2^-37 ≈ 7.3e-12`).
const LEVINSON_FAST_COND_LIMIT: f64 = 65536.0;

/// Maximum nonzero RHS exponent span (in binades) for uncompensated Levinson inner products; wider
/// multi-scale right-hand sides always use compensated/exact evaluation to preserve small
/// components across cancelling large components.
const WIDE_RHS_MAX_BINADES: i32 = 48;

/// Multiplicative upward rounding pad (`1 + 4 * EPSILON`) keeping scalar recurrences strictly
/// above true IEEE-754 vector norms.
const BOUND_ROUND_PAD: f64 = 1.0 + 4.0 * f64::EPSILON;

#[inline(always)]
fn dot2_neg_step(s: &mut f64, c: &mut f64, m: &mut f64, x: f64, y: f64) {
    let nx = -x;
    let p = nx * y;
    let ep = nx.mul_add(y, -p);
    let t = *s + p;
    let v = t - *s;
    let es = (*s - (t - v)) + (p - v);
    *s = t;
    *c += ep + es;
    *m += p.abs();
}

#[inline(always)]
fn merge_dot2(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
    let s = left.0 + right.0;
    let v = s - left.0;
    let e = (left.0 - (s - v)) + (right.0 - v);
    (s, (left.1 + right.1) + e)
}

#[inline(always)]
fn dot2_target_minus_4way(target: f64, a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for k in 0..4 {
            dot2_neg_step(&mut s[k], &mut c[k], &mut m[k], ca[k], cb[k]);
        }
    }
    for (k, (&x, &y)) in rem_a.iter().zip(rem_b).enumerate() {
        dot2_neg_step(&mut s[k], &mut c[k], &mut m[k], x, y);
    }

    let l01 = merge_dot2((s[0], c[0]), (s[1], c[1]));
    let l23 = merge_dot2((s[2], c[2]), (s[3], c[3]));
    let dot_pair = merge_dot2(l01, l23);
    let (sum, comp) = merge_dot2((target, 0.0), dot_pair);
    let mag = ((m[0] + m[1]) + (m[2] + m[3])) + target.abs();
    (sum + comp, mag)
}

/// Evaluate `target - sum_i a[i] * b[i]` on equal-length finite slices via four-lane compensated
/// `Dot2` arithmetic with exact [`scaled_triple_sum`] fallback on extreme cancellation or scale,
/// allowing sums smaller than $2^{-1075}$ to round cleanly to `0.0` while failing closed with
/// [`Error::NumericalInstability`] on genuine overflow beyond `f64::MAX`.
#[cold]
#[inline(never)]
fn compensated_target_minus_dot(target: f64, a: &[f64], b: &[f64]) -> Result<f64> {
    const MIN: f64 = f64::from_bits((1023 - 900) << 52);
    const MAX: f64 = f64::from_bits((1023 + 960) << 52);
    const COND_SCALE: f64 = f64::from_bits((1023 + 44) << 52);

    let (total, mag) = with_fma(
        #[inline(always)]
        || dot2_target_minus_4way(target, a, b),
    );
    let abs_total = total.abs();
    let steps = ((a.len() + 1) / 4 + 4) as f64;
    if (MIN..=MAX).contains(&abs_total)
        && steps < 67_108_864.0
        && (steps * steps) * mag <= COND_SCALE * abs_total
    {
        return Ok(total);
    }
    if total == 0.0
        && mag == 0.0
        && target == 0.0
        && a.iter().zip(b).all(|(&x, &y)| x == 0.0 || y == 0.0)
    {
        return Ok(0.0);
    }

    let terms = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| [-x, y, 1.0])
        .chain(core::iter::once([target, 1.0, 1.0]));
    let (mant, exp) = scaled_triple_sum(terms)?;
    let rounded = scale_by_pow2_exp(mant, exp);
    if rounded.is_finite() {
        Ok(rounded)
    } else {
        Err(Error::NumericalInstability {
            detail: "Toeplitz compensated inner product overflowed finite f64".to_owned(),
        })
    }
}

#[inline(always)]
fn fma4(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    [
        a[0].mul_add(b[0], c[0]),
        a[1].mul_add(b[1], c[1]),
        a[2].mul_add(b[2], c[2]),
        a[3].mul_add(b[3], c[3]),
    ]
}

#[inline(always)]
fn scale_fma4(alpha: f64, x: [f64; 4], y: [f64; 4]) -> [f64; 4] {
    [
        alpha.mul_add(x[0], y[0]),
        alpha.mul_add(x[1], y[1]),
        alpha.mul_add(x[2], y[2]),
        alpha.mul_add(x[3], y[3]),
    ]
}

/// Fixed-order 16-lane (4×4-wide) FMA inner product on equal-length slices.
///
/// Inlined inside an outer [`with_fma`] scope so all four `[f64; 4]` accumulators stay in 256-bit
/// SIMD registers while preserving `0`-ULP parity with scalar `f64::mul_add` builds.
#[inline(always)]
fn dot_16way(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = [0.0_f64; 4];
    let mut s1 = [0.0_f64; 4];
    let mut s2 = [0.0_f64; 4];
    let mut s3 = [0.0_f64; 4];

    let (qa, ra) = a.as_chunks::<16>();
    let (qb, rb) = b.as_chunks::<16>();
    for (ca, cb) in qa.iter().zip(qb) {
        let (la, _) = ca.as_chunks::<4>();
        let (lb, _) = cb.as_chunks::<4>();
        s0 = fma4(la[0], lb[0], s0);
        s1 = fma4(la[1], lb[1], s1);
        s2 = fma4(la[2], lb[2], s2);
        s3 = fma4(la[3], lb[3], s3);
    }
    let (va, ta) = ra.as_chunks::<4>();
    let (vb, tb) = rb.as_chunks::<4>();
    for (&ca, &cb) in va.iter().zip(vb) {
        s0 = fma4(ca, cb, s0);
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in ta.iter().zip(tb) {
        rem = x.mul_add(y, rem);
    }

    let p01 = [s0[0] + s1[0], s0[1] + s1[1], s0[2] + s1[2], s0[3] + s1[3]];
    let p23 = [s2[0] + s3[0], s2[1] + s3[1], s2[2] + s3[2], s2[3] + s3[3]];
    let p = [
        p01[0] + p23[0],
        p01[1] + p23[1],
        p01[2] + p23[2],
        p01[3] + p23[3],
    ];
    ((p[0] + p[1]) + (p[2] + p[3])) + rem
}

/// Simultaneous contiguous forward Durbin reflection update on `x[0..m-1]` and its bitwise
/// reversed mirror `x_rev[0..m-1]`.
///
/// Loads full `[f64; 4]` chunks by value before writing back so LLVM emits 256-bit `vmovupd` +
/// `vfmadd*pd` pairs without conservative cross-slice aliasing barriers across `Workspace` splits.
#[inline(always)]
fn durbin_update(neg_km: f64, x: &mut [f64], x_rev: &mut [f64]) {
    let (qx, rx) = x.as_chunks_mut::<8>();
    let (qr, rr) = x_rev.as_chunks_mut::<8>();
    for (cx, cr) in qx.iter_mut().zip(qr.iter_mut()) {
        let (lx, _) = cx.as_chunks_mut::<4>();
        let (lr, _) = cr.as_chunks_mut::<4>();
        let vx0 = lx[0];
        let vx1 = lx[1];
        let vr0 = lr[0];
        let vr1 = lr[1];
        lx[0] = scale_fma4(neg_km, vr0, vx0);
        lx[1] = scale_fma4(neg_km, vr1, vx1);
        lr[0] = scale_fma4(neg_km, vx0, vr0);
        lr[1] = scale_fma4(neg_km, vx1, vr1);
    }
    let (vx, tx) = rx.as_chunks_mut::<4>();
    let (vr, tr) = rr.as_chunks_mut::<4>();
    for (cx, cr) in vx.iter_mut().zip(vr.iter_mut()) {
        let x0 = *cx;
        let r0 = *cr;
        *cx = scale_fma4(neg_km, r0, x0);
        *cr = scale_fma4(neg_km, x0, r0);
    }
    for (xv, rv) in tx.iter_mut().zip(tr.iter_mut()) {
        let xj = *xv;
        let xr = *rv;
        *xv = neg_km.mul_add(xr, xj);
        *rv = neg_km.mul_add(xj, xr);
    }
}

/// Contiguous forward Levinson update `u_rev[j] <- (-mu_m) * x[j] + u_rev[j]` updating the
/// tail-aligned reversed solution vector in place against the forward Durbin vector `x`.
///
/// Stages all `[f64; 4]` chunk loads before writes so SLP vectorization packs all four 256-bit
/// `vfmadd*pd` lanes per 16-element strip cleanly.
#[inline(always)]
fn levinson_update(neg_mu: f64, x: &[f64], u_rev: &mut [f64]) {
    let (qx, rx) = x.as_chunks::<16>();
    let (qu, ru) = u_rev.as_chunks_mut::<16>();
    for (cx, cu) in qx.iter().zip(qu.iter_mut()) {
        let (lx, _) = cx.as_chunks::<4>();
        let (lu, _) = cu.as_chunks_mut::<4>();
        let x0 = lx[0];
        let x1 = lx[1];
        let x2 = lx[2];
        let x3 = lx[3];
        let u0 = lu[0];
        let u1 = lu[1];
        let u2 = lu[2];
        let u3 = lu[3];
        lu[0] = scale_fma4(neg_mu, x0, u0);
        lu[1] = scale_fma4(neg_mu, x1, u1);
        lu[2] = scale_fma4(neg_mu, x2, u2);
        lu[3] = scale_fma4(neg_mu, x3, u3);
    }
    let (vx, tx) = rx.as_chunks::<4>();
    let (vu, tu) = ru.as_chunks_mut::<4>();
    for (&cx, cu) in vx.iter().zip(vu.iter_mut()) {
        let u0 = *cu;
        *cu = scale_fma4(neg_mu, cx, u0);
    }
    for (&xv, uv) in tx.iter().zip(tu.iter_mut()) {
        *uv = neg_mu.mul_add(xv, *uv);
    }
}

/// Certified upward-padded `(||s||_1, ||s||_inf)` refresh scan used lazily when scalar triangle
/// bounds accumulate slack across many non-zero reflections.
#[inline(always)]
fn slice_l1_and_max(s: &[f64]) -> (f64, f64) {
    let mut l = [0.0_f64; 4];
    let mut m = [0.0_f64; 4];
    let (chunks, rem) = s.as_chunks::<4>();
    for c in chunks {
        for k in 0..4 {
            let a = c[k].abs();
            l[k] += a;
            m[k] = m[k].max(a);
        }
    }
    for (k, &v) in rem.iter().enumerate() {
        let a = v.abs();
        l[k] += a;
        m[k] = m[k].max(a);
    }
    let raw_l1 = (l[0] + l[1]) + (l[2] + l[3]);
    let pad = 1.0 + ((s.len() / 4 + 4) as f64) * f64::EPSILON;
    let max_abs = m[0].max(m[1]).max(m[2]).max(m[3]);
    (raw_l1 * pad, max_abs)
}

/// Compute a non-positive finite diagnostic Schur complement value in the caller's original units
/// when step `m` fails positive definiteness (`|alpha_m| >= e_prev`).
#[cold]
#[inline(never)]
fn failed_schur_pivot(e_prev: f64, alpha_m: f64, inv_shift: i32) -> f64 {
    if !alpha_m.is_finite() {
        return -f64::MAX;
    }
    if alpha_m.abs() == e_prev {
        return 0.0;
    }
    let ratio = alpha_m / e_prev;
    let schur_scaled = (-alpha_m).mul_add(ratio, e_prev);
    let restored = scale_by_pow2_exp(schur_scaled, inv_shift);
    if restored.is_nan() || restored > 0.0 {
        0.0
    } else if restored == f64::NEG_INFINITY {
        -f64::MAX
    } else {
        restored
    }
}

/// Running Schur complement and certified norm bounds for Durbin's recursion.
struct DurbinState {
    e: f64,
    r_shift: i32,
    r_abs_max: f64,
    r_l1: f64,
    x_l1_ub: f64,
    x_max_ub: f64,
    x_slack: f64,
}

impl DurbinState {
    #[inline(always)]
    const fn new(r0_scaled: f64, r_shift: i32) -> Self {
        Self {
            e: r0_scaled,
            r_shift,
            r_abs_max: 0.0,
            r_l1: 0.0,
            x_l1_ub: 0.0,
            x_max_ub: 0.0,
            x_slack: 1.0,
        }
    }

    /// Execute step `m` (`1 <= m <= p`) of Durbin's recursion on power-of-two equilibrated inputs:
    /// scales `rm_orig` into `r_scaled[m]`, evaluates $\alpha_m$ via certified 16-way FMA with
    /// automatic compensated/exact fallback, certifies $|k_m| < 1$ and $e_m > 0$, and updates
    /// forward `x_work[0..m]` and tail-aligned reversed `x_rev_work[p_cap - m..p_cap]` in place.
    #[inline(always)]
    fn step(
        &mut self,
        m: usize,
        rm_orig: f64,
        r_scaled: &mut [f64],
        x_work: &mut [f64],
        x_rev_work: &mut [f64],
    ) -> Result<f64> {
        let rm_scaled = scale_by_pow2_exp(rm_orig, self.r_shift);
        if !rm_scaled.is_finite() {
            // Since `r_orig[0]` scaled into `[1.0, 2.0)`, `rm_scaled` can overflow only when
            // `|r_orig[m]| >> r_orig[0]`, so the 2x2 principal submatrix `[[r_0, r_m], [r_m, r_0]]`
            // is strictly indefinite.
            return Err(Error::NotPositiveDefinite {
                pivot_index: m,
                pivot_value: -f64::MAX,
            });
        }
        r_scaled[m] = rm_scaled;

        let p_cap = x_rev_work.len();
        let alpha_m = if m == 1 || self.x_max_ub == 0.0 || self.r_abs_max == 0.0 {
            rm_scaled
        } else {
            let len = m - 1;
            let x_rev_slice = &x_rev_work[p_cap - len..p_cap];
            let r_slice = &r_scaled[1..m];
            let steps = ((len / 16) + 5) as f64;
            let mut dot_bound = (self.x_l1_ub * self.r_abs_max).min(self.x_max_ub * self.r_l1);
            if (!dot_bound.is_finite() || steps * dot_bound > DURBIN_FAST_COND_LIMIT * self.e)
                && self.x_slack > 4.0
            {
                let (true_l1, true_max) = slice_l1_and_max(x_rev_slice);
                self.x_l1_ub = true_l1;
                self.x_max_ub = true_max;
                self.x_slack = 1.0;
                dot_bound = (self.x_l1_ub * self.r_abs_max).min(self.x_max_ub * self.r_l1);
            }
            if !dot_bound.is_finite()
                || dot_bound < SAFE_DOT_MIN
                || dot_bound > SAFE_DOT_MAX
                || rm_scaled.abs() > SAFE_DOT_MAX
                || steps * dot_bound > DURBIN_FAST_COND_LIMIT * self.e
            {
                compensated_target_minus_dot(rm_scaled, x_rev_slice, r_slice)?
            } else {
                let s_fast = dot_16way(x_rev_slice, r_slice);
                let alpha_fast = rm_scaled - s_fast;
                let gap = self.e - alpha_fast.abs();
                if alpha_fast.is_finite()
                    && gap > 0.0
                    && steps * dot_bound <= DURBIN_FAST_COND_LIMIT * gap
                {
                    alpha_fast
                } else if self.x_slack > 4.0 {
                    let (true_l1, true_max) = slice_l1_and_max(x_rev_slice);
                    self.x_l1_ub = true_l1;
                    self.x_max_ub = true_max;
                    self.x_slack = 1.0;
                    let tight_bound =
                        (self.x_l1_ub * self.r_abs_max).min(self.x_max_ub * self.r_l1);
                    if alpha_fast.is_finite()
                        && gap > 0.0
                        && (SAFE_DOT_MIN..=SAFE_DOT_MAX).contains(&tight_bound)
                        && steps * tight_bound <= DURBIN_FAST_COND_LIMIT * gap
                    {
                        alpha_fast
                    } else {
                        compensated_target_minus_dot(rm_scaled, x_rev_slice, r_slice)?
                    }
                } else {
                    compensated_target_minus_dot(rm_scaled, x_rev_slice, r_slice)?
                }
            }
        };

        if alpha_m.abs() >= self.e {
            return Err(Error::NotPositiveDefinite {
                pivot_index: m,
                pivot_value: failed_schur_pivot(self.e, alpha_m, -self.r_shift),
            });
        }

        let k_m = alpha_m / self.e;
        let km_abs = k_m.abs();
        let one_minus_k2 = if km_abs >= 0.5 {
            // Exact Sterbenz subtraction on the cancelling factor (`1 - k_m` or `1 + k_m`).
            (1.0 - k_m) * (1.0 + k_m)
        } else {
            (-k_m).mul_add(k_m, 1.0)
        };
        let e_next = self.e * one_minus_k2;
        if km_abs >= 1.0 || one_minus_k2 <= 0.0 || e_next <= 0.0 || !e_next.is_finite() {
            return Err(Error::NotPositiveDefinite {
                pivot_index: m,
                pivot_value: failed_schur_pivot(self.e, alpha_m, -self.r_shift),
            });
        }
        self.e = e_next;

        let rm_abs = rm_scaled.abs();
        self.r_abs_max = self.r_abs_max.max(rm_abs);
        self.r_l1 = (self.r_l1 + rm_abs) * BOUND_ROUND_PAD;

        if m == 1 {
            x_work[0] = k_m;
            x_rev_work[p_cap - 1] = k_m;
            self.x_l1_ub = km_abs;
            self.x_max_ub = km_abs;
            self.x_slack = 1.0;
        } else {
            let len = m - 1;
            if k_m != 0.0 {
                durbin_update(
                    -k_m,
                    &mut x_work[..len],
                    &mut x_rev_work[p_cap - len..p_cap],
                );
            }
            x_work[len] = k_m;
            x_rev_work[p_cap - m] = k_m;
            if k_m != 0.0 {
                let factor = 1.0 + km_abs;
                self.x_l1_ub = factor.mul_add(self.x_l1_ub, km_abs) * BOUND_ROUND_PAD;
                self.x_max_ub = ((factor * self.x_max_ub) * BOUND_ROUND_PAD).max(km_abs);
                self.x_slack *= factor;
                if !self.x_max_ub.is_finite() && x_work[..m].iter().any(|v| !v.is_finite()) {
                    return Err(Error::NumericalInstability {
                        detail: format!("Durbin recursion overflowed finite f64 at step {m}"),
                    });
                }
            }
        }

        Ok(k_m)
    }
}

/// Exact 64-byte aligned [`Workspace`] byte budget required by
/// [`durbin_toeplitz_into`] for order `p` (`first_col.len() == p + 1`) to execute with strictly
/// `0` heap allocations.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if `p` overflows workspace byte arithmetic.
pub fn durbin_toeplitz_workspace_bytes(p: usize) -> Result<usize> {
    if p == 0 {
        return Ok(0);
    }
    let r_len = p.checked_add(1).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let b_r = Workspace::bytes_for::<f64>(r_len)?;
    let b_p = Workspace::bytes_for::<f64>(p)?;
    b_r.checked_add(b_p)
        .and_then(|s| s.checked_add(b_p))
        .and_then(|s| s.checked_add(b_p))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Exact 64-byte aligned [`Workspace`] byte budget required by
/// [`solve_symmetric_toeplitz_into`] for an $n \times n$ system to execute with strictly `0` heap
/// allocations.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if `n` overflows workspace byte arithmetic.
pub fn symmetric_toeplitz_workspace_bytes(n: usize) -> Result<usize> {
    if n <= 1 {
        return Ok(0);
    }
    let r_len = n.checked_add(1).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let b_r = Workspace::bytes_for::<f64>(r_len)?;
    let b_n = Workspace::bytes_for::<f64>(n)?;
    let b_nm1 = Workspace::bytes_for::<f64>(n - 1)?;
    b_r.checked_add(b_n)
        .and_then(|s| s.checked_add(b_n))
        .and_then(|s| s.checked_add(b_nm1))
        .and_then(|s| s.checked_add(b_n))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Solve the $p \times p$ symmetric positive-definite Toeplitz system
/// $T_p x = [r_1, \dots, r_p]^\top$ in $O(p^2)$ time via Durbin's algorithm (Golub & Van Loan
/// §4.7.2) with strictly `0` heap allocations when `ws` holds
/// [`durbin_toeplitz_workspace_bytes`]`(p)`.
///
/// `first_col` has length $p + 1$ ($[r_0, r_1, \dots, r_p]$, with $(T_p)_{i, j} = r_{|i - j|}$
/// for $0 \le i, j < p$). On success:
/// - writes $x \in \mathbb{R}^p$ into `out_solution`;
/// - if `out_reflections` is `Some(refl)`, writes the $p$ reflection scalars
///   $k_1, \dots, k_p \in (-1, 1)$ into `refl`;
/// - returns the strictly positive Schur complement residual
///   $e_p = r_0 - \sum_{j=1}^p r_j x_j = r_0 \prod_{m=1}^p (1 - k_m^2) > 0$.
///
/// Caller output slices remain completely unmodified if any error is returned.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `first_col` is empty, [`Error::DimensionMismatch`] if
/// `out_solution.len() != first_col.len() - 1` or `out_reflections` has length `!= p`,
/// [`Error::NonFiniteInput`] if `first_col` contains `NaN` or `±Inf`,
/// [`Error::NotPositiveDefinite`] if $r_0 \le 0$ or any leading principal Toeplitz minor up to
/// order $p + 1$ fails strict positive definiteness ($|k_m| \ge 1$ or $e_m \le 0$),
/// [`Error::AllocationFailed`] if workspace growth fails, or [`Error::NumericalInstability`] on
/// overflow or unrepresentable underflow.
pub fn durbin_toeplitz_into(
    first_col: &[f64],
    out_solution: &mut [f64],
    out_reflections: Option<&mut [f64]>,
    ws: &mut Workspace,
) -> Result<f64> {
    if first_col.is_empty() {
        return Err(Error::InvalidInput {
            detail: "durbin_toeplitz_into requires non-empty first_col (length p + 1 >= 1)"
                .to_owned(),
        });
    }
    let p = first_col.len() - 1;
    if out_solution.len() != p {
        return Err(Error::DimensionMismatch {
            context: "durbin_toeplitz_into out_solution length".to_owned(),
            expected: p,
            actual: out_solution.len(),
        });
    }
    if let Some(ref refl) = out_reflections
        && refl.len() != p
    {
        return Err(Error::DimensionMismatch {
            context: "durbin_toeplitz_into out_reflections length".to_owned(),
            expected: p,
            actual: refl.len(),
        });
    }
    validate_finite_slice_named("first_col", first_col)?;

    let r0 = first_col[0];
    if r0 <= 0.0 {
        return Err(Error::NotPositiveDefinite {
            pivot_index: 0,
            pivot_value: r0,
        });
    }
    if p == 0 {
        return Ok(r0);
    }

    let r_exp = ilog2_floor_pos(r0);
    let r_shift = -r_exp;

    let needed = durbin_toeplitz_workspace_bytes(p)?;
    let frame = ws.try_scope(needed)?;
    let (r_scaled, frame) = frame.try_alloc::<f64>(p + 1)?;
    let (x_work, frame) = frame.try_alloc::<f64>(p)?;
    let (k_work, frame) = frame.try_alloc::<f64>(p)?;
    let (x_rev_work, _) = frame.try_alloc::<f64>(p)?;

    let r0_scaled = scale_by_pow2_exp(r0, r_shift);
    r_scaled[0] = r0_scaled;
    let record_reflections = out_reflections.is_some();

    let e = with_fma(
        #[inline(always)]
        || -> Result<f64> {
            let mut durbin = DurbinState::new(r0_scaled, r_shift);
            for m in 1..=p {
                let k_m = durbin.step(m, first_col[m], r_scaled, x_work, x_rev_work)?;
                if record_reflections {
                    k_work[m - 1] = k_m;
                }
            }
            Ok(durbin.e)
        },
    )?;

    if x_work.iter().any(|v| !v.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "durbin_toeplitz_into solution overflowed finite f64".to_owned(),
        });
    }

    let had_nonzero_rhs = first_col[1..].iter().any(|&v| v != 0.0);
    if had_nonzero_rhs && !x_work.iter().any(|&v| v != 0.0) {
        return Err(Error::NumericalInstability {
            detail: "durbin_toeplitz_into solution underflowed to zero".to_owned(),
        });
    }

    let schur_residual = scale_by_pow2_exp(e, r_exp);
    if !schur_residual.is_finite() || schur_residual <= 0.0 {
        return Err(Error::NumericalInstability {
            detail:
                "durbin_toeplitz_into Schur complement residual outside positive finite f64 range"
                    .to_owned(),
        });
    }

    out_solution.copy_from_slice(x_work);
    if let Some(refl) = out_reflections {
        refl.copy_from_slice(k_work);
    }
    Ok(schur_residual)
}

/// Solve an $n \times n$ symmetric positive-definite Toeplitz linear system $T x = b$ into `out`
/// in $O(n^2)$ time via Levinson's algorithm (Golub & Van Loan §4.7.3), where
/// $T_{i, j} = \text{first\_col}[|i - j|]$ for $0 \le i, j < n$.
///
/// Performs strictly `0` heap allocations when `ws` holds
/// [`symmetric_toeplitz_workspace_bytes`]`(n)`, equilibrates `first_col` and `rhs` by exact
/// powers of two, and leaves `out` completely unmodified on any error.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `first_col` is empty, [`Error::DimensionMismatch`] if
/// `rhs.len() != first_col.len()` or `out.len() != first_col.len()`, [`Error::NonFiniteInput`] if
/// `first_col` or `rhs` contains `NaN` or `±Inf`, [`Error::NotPositiveDefinite`] if $T$ fails
/// strict positive definiteness ($r_0 \le 0$ or $|k_m| \ge 1$ / $e_m \le 0$ for any
/// $1 \le m < n$), [`Error::AllocationFailed`] if workspace growth fails, or
/// [`Error::NumericalInstability`] if the solution overflows `f64::MAX` or a nonzero `rhs`
/// underflows entirely to zero.
pub fn solve_symmetric_toeplitz_into(
    first_col: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    ws: &mut Workspace,
) -> Result<()> {
    if first_col.is_empty() {
        return Err(Error::InvalidInput {
            detail: "solve_symmetric_toeplitz_into requires non-empty first_col".to_owned(),
        });
    }
    let n = first_col.len();
    if rhs.len() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_symmetric_toeplitz_into rhs length".to_owned(),
            expected: n,
            actual: rhs.len(),
        });
    }
    if out.len() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_symmetric_toeplitz_into out length".to_owned(),
            expected: n,
            actual: out.len(),
        });
    }
    validate_finite_slice_named("first_col", first_col)?;
    validate_finite_slice_named("rhs", rhs)?;

    let r0 = first_col[0];
    if r0 <= 0.0 {
        return Err(Error::NotPositiveDefinite {
            pivot_index: 0,
            pivot_value: r0,
        });
    }

    if n == 1 {
        let b0 = rhs[0];
        if b0 == 0.0 {
            out[0] = 0.0;
            return Ok(());
        }
        let x0 = b0 / r0;
        if !x0.is_finite() || x0 == 0.0 {
            return Err(Error::NumericalInstability {
                detail:
                    "solve_symmetric_toeplitz_into 1x1 quotient outside representable f64 range"
                        .to_owned(),
            });
        }
        out[0] = x0;
        return Ok(());
    }

    let r_exp = ilog2_floor_pos(r0);
    let r_shift = -r_exp;
    let mut b_min_exp = i32::MAX;
    let mut b_max_exp = i32::MIN;
    for &bi in rhs {
        if bi != 0.0 {
            let eb = ilog2_floor_pos(bi);
            b_min_exp = b_min_exp.min(eb);
            b_max_exp = b_max_exp.max(eb);
        }
    }
    let has_nonzero_rhs = b_min_exp <= b_max_exp;
    let (b_shift, b_entered_subnormal) = if has_nonzero_rhs {
        let lo_cap = -1022 - b_min_exp;
        let hi_cap = 960 - b_max_exp;
        if lo_cap <= hi_cap {
            let mid = ((i64::from(b_min_exp) + i64::from(b_max_exp)) / 2) as i32;
            ((-mid).clamp(lo_cap, hi_cap), false)
        } else {
            (hi_cap, true)
        }
    } else {
        (0, false)
    };

    let needed = symmetric_toeplitz_workspace_bytes(n)?;
    let frame = ws.try_scope(needed)?;
    let (r_scaled, frame) = frame.try_alloc::<f64>(n + 1)?;
    let (b_scaled, frame) = frame.try_alloc::<f64>(n)?;
    let (u_rev_work, frame) = frame.try_alloc::<f64>(n)?;
    let (x_work, frame) = frame.try_alloc::<f64>(n - 1)?;
    let (x_rev_full, _) = frame.try_alloc::<f64>(n)?;
    let x_rev_work = &mut x_rev_full[..n - 1];

    let r0_scaled = scale_by_pow2_exp(r0, r_shift);
    r_scaled[0] = r0_scaled;
    let mut rhs_lost_bits = false;
    if has_nonzero_rhs {
        for (dst, &bi) in b_scaled.iter_mut().zip(rhs.iter()) {
            let scaled = scale_by_pow2_exp(bi, b_shift);
            if !scaled.is_finite() || scale_by_pow2_exp(scaled, -b_shift) != bi {
                rhs_lost_bits = true;
            }
            *dst = scaled;
        }
    }
    let active_rhs = has_nonzero_rhs && !rhs_lost_bits;
    let wide_rhs = has_nonzero_rhs
        && i64::from(b_max_exp) - i64::from(b_min_exp) > i64::from(WIDE_RHS_MAX_BINADES);

    let mut u_l1_ub = 0.0_f64;
    let mut u_max_ub = 0.0_f64;
    if active_rhs {
        let u0 = b_scaled[0] / r0_scaled;
        if !u0.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "solve_symmetric_toeplitz_into initial quotient overflowed finite f64"
                    .to_owned(),
            });
        }
        u_rev_work[n - 1] = u0;
        let u0_abs = u0.abs();
        u_l1_ub = u0_abs;
        u_max_ub = u0_abs;
    }

    with_fma(
        #[inline(always)]
        || -> Result<()> {
            let mut durbin = DurbinState::new(r0_scaled, r_shift);
            let mut u_steps_since_tighten = 0_usize;
            for m in 1..n {
                let _ = durbin.step(m, first_col[m], r_scaled, x_work, x_rev_work)?;

                if active_rhs {
                    let bm = b_scaled[m];
                    let u_rev_slice = &u_rev_work[n - m..n];
                    let r_slice = &r_scaled[1..=m];
                    let beta_m = if u_max_ub == 0.0 || durbin.r_abs_max == 0.0 {
                        bm
                    } else if wide_rhs {
                        compensated_target_minus_dot(bm, u_rev_slice, r_slice)?
                    } else {
                        let steps = ((m / 16) + 5) as f64;
                        let x_amp = 1.0 + durbin.x_l1_ub;
                        let mut dot_bound =
                            (u_l1_ub * durbin.r_abs_max).min(u_max_ub * durbin.r_l1);
                        let mut amp_bound = steps * dot_bound * x_amp;
                        if !amp_bound.is_finite() && u_steps_since_tighten >= 8 {
                            let (true_l1, true_max) = slice_l1_and_max(u_rev_slice);
                            u_l1_ub = true_l1;
                            u_max_ub = true_max;
                            u_steps_since_tighten = 0;
                            dot_bound = (u_l1_ub * durbin.r_abs_max).min(u_max_ub * durbin.r_l1);
                            amp_bound = steps * dot_bound * x_amp;
                        }
                        if !amp_bound.is_finite()
                            || dot_bound < SAFE_DOT_MIN
                            || dot_bound > SAFE_DOT_MAX
                            || bm.abs() > SAFE_DOT_MAX
                        {
                            compensated_target_minus_dot(bm, u_rev_slice, r_slice)?
                        } else {
                            let s_fast = dot_16way(u_rev_slice, r_slice);
                            let beta_fast = bm - s_fast;
                            let e_u_scale = (durbin.e * u_max_ub).max(beta_fast.abs());
                            if beta_fast.is_finite()
                                && amp_bound <= LEVINSON_FAST_COND_LIMIT * e_u_scale
                            {
                                beta_fast
                            } else if u_steps_since_tighten >= 8 {
                                let (true_l1, true_max) = slice_l1_and_max(u_rev_slice);
                                u_l1_ub = true_l1;
                                u_max_ub = true_max;
                                u_steps_since_tighten = 0;
                                let tight_dot =
                                    (u_l1_ub * durbin.r_abs_max).min(u_max_ub * durbin.r_l1);
                                let tight_amp = steps * tight_dot * x_amp;
                                let tight_scale = (durbin.e * u_max_ub).max(beta_fast.abs());
                                if beta_fast.is_finite()
                                    && (SAFE_DOT_MIN..=SAFE_DOT_MAX).contains(&tight_dot)
                                    && tight_amp <= LEVINSON_FAST_COND_LIMIT * tight_scale
                                {
                                    beta_fast
                                } else {
                                    compensated_target_minus_dot(bm, u_rev_slice, r_slice)?
                                }
                            } else {
                                compensated_target_minus_dot(bm, u_rev_slice, r_slice)?
                            }
                        }
                    };

                    let mu_m = beta_m / durbin.e;
                    if !mu_m.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "solve_symmetric_toeplitz_into Levinson step {m} overflowed finite f64"
                            ),
                        });
                    }
                    if mu_m != 0.0 {
                        levinson_update(-mu_m, &x_work[..m], &mut u_rev_work[n - m..n]);
                    }
                    u_rev_work[n - 1 - m] = mu_m;
                    let mu_abs = mu_m.abs();
                    if mu_abs != 0.0 {
                        u_l1_ub =
                            (mu_abs.mul_add(durbin.x_l1_ub, u_l1_ub) + mu_abs) * BOUND_ROUND_PAD;
                        u_max_ub = (mu_abs.mul_add(durbin.x_max_ub, u_max_ub) * BOUND_ROUND_PAD)
                            .max(mu_abs);
                        u_steps_since_tighten += 1;
                        if !u_max_ub.is_finite()
                            && u_rev_work[n - 1 - m..n].iter().any(|v| !v.is_finite())
                        {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "solve_symmetric_toeplitz_into intermediate solution overflowed at step {m}"
                                ),
                            });
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    if !has_nonzero_rhs {
        out.fill(0.0);
        return Ok(());
    }
    if rhs_lost_bits {
        return Err(Error::NumericalInstability {
            detail: "solve_symmetric_toeplitz_into wide-range rhs scaling would discard input bits"
                .to_owned(),
        });
    }

    let restore_shift = r_shift - b_shift;
    let nontrivial_matrix = r0_scaled != 1.0 || first_col[1..].iter().any(|&v| v != 0.0);
    let mut any_nonzero = false;
    // Restore and un-reverse `u_rev_work` into dead scratch `b_scaled` first so `out` stays
    // completely unmodified if any entry overflows or loses subnormal precision.
    for (dst, &u_val) in b_scaled.iter_mut().zip(u_rev_work.iter().rev()) {
        if b_entered_subnormal
            && nontrivial_matrix
            && restore_shift > 0
            && u_val != 0.0
            && u_val.abs() < f64::MIN_POSITIVE
        {
            return Err(Error::NumericalInstability {
                detail: "solve_symmetric_toeplitz_into wide-range subnormal intermediate lost significand bits"
                    .to_owned(),
            });
        }
        let restored = scale_by_pow2_exp(u_val, restore_shift);
        if !restored.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "solve_symmetric_toeplitz_into restored solution overflowed finite f64"
                    .to_owned(),
            });
        }
        any_nonzero |= restored != 0.0;
        *dst = restored;
    }
    if !any_nonzero {
        return Err(Error::NumericalInstability {
            detail: "solve_symmetric_toeplitz_into nonzero rhs underflowed entirely to zero"
                .to_owned(),
        });
    }

    out.copy_from_slice(b_scaled);
    Ok(())
}

/// Solve an $n \times n$ symmetric positive-definite Toeplitz linear system $T x = b$ in $O(n^2)$
/// time via Levinson's algorithm, returning a newly allocated 64-byte aligned [`Col<f64>`].
///
/// # Errors
///
/// Propagates errors from [`solve_symmetric_toeplitz_into`] or [`Error::AllocationFailed`].
pub fn solve_symmetric_toeplitz(first_col: &[f64], rhs: &[f64]) -> Result<Col<f64>> {
    if first_col.is_empty() {
        return Err(Error::InvalidInput {
            detail: "solve_symmetric_toeplitz requires non-empty first_col".to_owned(),
        });
    }
    let n = first_col.len();
    if rhs.len() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_symmetric_toeplitz rhs length".to_owned(),
            expected: n,
            actual: rhs.len(),
        });
    }
    let mut out = Col::<f64>::try_zeros(n)?;
    let mut ws = Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(n)?)?;
    solve_symmetric_toeplitz_into(first_col, rhs, out.as_mut_slice(), &mut ws)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Col, Error, Mat, Workspace, l2_norm};

    use super::{
        durbin_toeplitz_into, durbin_toeplitz_workspace_bytes, solve_symmetric_toeplitz,
        solve_symmetric_toeplitz_into, symmetric_toeplitz_workspace_bytes,
    };
    use crate::{Cholesky, ThinSvd};

    fn bits_vec(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    fn build_toeplitz_mat(first_col: &[f64]) -> Mat<f64> {
        let n = first_col.len();
        Mat::from_fn(n, n, |i, j| first_col[i.abs_diff(j)])
    }

    #[test]
    fn issue_22_worked_example_and_analytical_dyadic_cases() {
        // Worked case from #22: first_col = [1.0, 0.5, 0.25], rhs = [0.5, 0.25, 0.125] -> [0.5, 0.0, 0.0].
        let r3 = [1.0, 0.5, 0.25];
        let b3 = [0.5, 0.25, 0.125];
        let x = solve_symmetric_toeplitz(&r3, &b3).unwrap();
        assert!((x[0] - 0.5).abs() <= 1e-15);
        assert!(x[1].abs() <= 1e-15);
        assert!(x[2].abs() <= 1e-15);

        let mut x_into = [-9.0_f64; 3];
        let mut ws =
            Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(3).unwrap()).unwrap();
        let cap_before = ws.capacity_bytes();
        solve_symmetric_toeplitz_into(&r3, &b3, &mut x_into, &mut ws).unwrap();
        assert_eq!(ws.capacity_bytes(), cap_before);
        for i in 0..3 {
            assert_eq!(x_into[i].to_bits(), x[i].to_bits());
        }

        // Durbin worked case: first_col = [1.0, 0.5, 0.25, 0.125] -> x = [0.5, 0, 0],
        // reflections = [0.5, 0, 0], schur_residual = 0.75.
        let r_durbin = [1.0, 0.5, 0.25, 0.125];
        let mut sol = [-1.0_f64; 3];
        let mut refl = [-1.0_f64; 3];
        let mut d_ws =
            Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(3).unwrap()).unwrap();
        let d_cap = d_ws.capacity_bytes();
        let schur = durbin_toeplitz_into(&r_durbin, &mut sol, Some(&mut refl), &mut d_ws).unwrap();
        assert_eq!(d_ws.capacity_bytes(), d_cap);
        assert!((sol[0] - 0.5).abs() <= 1e-15);
        assert!(sol[1].abs() <= 1e-15);
        assert!(sol[2].abs() <= 1e-15);
        assert!((refl[0] - 0.5).abs() <= 1e-15);
        assert!(refl[1].abs() <= 1e-15);
        assert!(refl[2].abs() <= 1e-15);
        assert!((schur - 0.75).abs() <= 1e-15);

        // `out_reflections = None` produces bitwise-identical solution and Schur residual.
        let mut sol_no_refl = [0.0_f64; 3];
        let schur2 = durbin_toeplitz_into(&r_durbin, &mut sol_no_refl, None, &mut d_ws).unwrap();
        assert_eq!(bits_vec(&sol_no_refl), bits_vec(&sol));
        assert_eq!(schur2.to_bits(), schur.to_bits());

        // Non-trivial 2x2 analytical rational case: `first_col = [4.0, 2.0, 1.5]` ->
        // `x = [5/12, 1/6]`, `k = [1/2, 1/6]`, `schur = 35/12`.
        let mut sol2 = [0.0_f64; 2];
        let mut refl2 = [0.0_f64; 2];
        let e2 =
            durbin_toeplitz_into(&[4.0, 2.0, 1.5], &mut sol2, Some(&mut refl2), &mut d_ws).unwrap();
        assert!((sol2[0] - 5.0 / 12.0).abs() <= 1e-15);
        assert!((sol2[1] - 1.0 / 6.0).abs() <= 1e-15);
        assert!((refl2[0] - 0.5).abs() <= 1e-15);
        assert!((refl2[1] - 1.0 / 6.0).abs() <= 1e-15);
        assert!((e2 - 35.0 / 12.0).abs() <= 1e-15);

        // Base case `p = 0`: `first_col = [3.5]` -> `schur_residual = 3.5` with 0 workspace bytes.
        let mut empty_ws = Workspace::new();
        let e0 = durbin_toeplitz_into(&[3.5], &mut [], Some(&mut []), &mut empty_ws).unwrap();
        assert_eq!(e0, 3.5);
        assert_eq!(empty_ws.capacity_bytes(), 0);
    }

    #[test]
    fn spd_toeplitz_matches_dense_cholesky_across_orders_and_ill_conditioned_spectra() {
        // Family 1: Spectral-mixture oscillatory SPD Toeplitz across p in {1, 2, 3, 8, 32, 64}.
        let modes: [(f64, f64, f64); 5] = [
            (0.40, 0.85, 0.37),
            (0.25, 0.72, 1.13),
            (0.18, 0.91, 2.05),
            (0.12, 0.60, 2.71),
            (0.05, 0.00, 0.00),
        ];
        for &p in &[1_usize, 2, 3, 8, 32, 64] {
            let r_ext: Vec<f64> = (0..=p)
                .map(|k| {
                    modes
                        .iter()
                        .map(|&(w, rho, theta)| w * rho.powi(k as i32) * ((k as f64) * theta).cos())
                        .sum()
                })
                .collect();
            let r_n = &r_ext[..p];
            let rhs: Vec<f64> = (0..p)
                .map(|i| (((i + 1) * 7) as f64 * 0.43).sin() - 0.35 * ((i as f64) * 0.9).cos())
                .collect();

            let t_mat = build_toeplitz_mat(r_n);
            let chol = Cholesky::factor(t_mat.as_ref()).unwrap();
            let svd = ThinSvd::factor_thin(t_mat.as_ref()).unwrap();
            let cond = svd.condition_number();
            let ref_sol = chol.solve(Col::from_slice(&rhs).as_ref()).unwrap();

            let mut ws =
                Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(p).unwrap())
                    .unwrap();
            let cap = ws.capacity_bytes();
            let mut got_sol = vec![0.0_f64; p];
            solve_symmetric_toeplitz_into(r_n, &rhs, &mut got_sol, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), cap);

            let diff: Vec<f64> = (0..p).map(|i| got_sol[i] - ref_sol[i]).collect();
            let rel_err = l2_norm(&diff) / l2_norm(ref_sol.as_slice());
            assert!(
                rel_err <= 1e-12 * cond,
                "oscillatory p={p}: rel_err={rel_err:.3e}, cond={cond:.3e}"
            );

            // Durbin parity against dense `Cholesky` + log-determinant product identity.
            let mut d_ws =
                Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(p).unwrap())
                    .unwrap();
            let d_cap = d_ws.capacity_bytes();
            let mut d_sol = vec![0.0_f64; p];
            let mut d_refl = vec![0.0_f64; p];
            let schur =
                durbin_toeplitz_into(&r_ext, &mut d_sol, Some(&mut d_refl), &mut d_ws).unwrap();
            assert_eq!(d_ws.capacity_bytes(), d_cap);
            assert!(d_refl.iter().all(|&km| km.abs() < 1.0));

            let ref_durbin = chol.solve(Col::from_slice(&r_ext[1..]).as_ref()).unwrap();
            let d_diff: Vec<f64> = (0..p).map(|i| d_sol[i] - ref_durbin[i]).collect();
            let d_rel = l2_norm(&d_diff) / l2_norm(ref_durbin.as_slice()).max(1e-30);
            assert!(
                d_rel <= 1e-12 * cond,
                "durbin p={p}: d_rel={d_rel:.3e}, cond={cond:.3e}"
            );

            // Verify `det(T_{p+1}) / det(T_p) == schur` against dense Cholesky `log_det`.
            let t_ext = build_toeplitz_mat(&r_ext);
            let chol_ext = Cholesky::factor(t_ext.as_ref()).unwrap();
            let log_schur_ref = chol_ext.log_det() - chol.log_det();
            assert!((schur.ln() - log_schur_ref).abs() <= 1e-11 * cond);
        }

        // Family 2: Ill-conditioned geometric (`r_k = 0.99^k` up to p=64) and near-singular
        // harmonic + ridge (`1e-6 * I + rank-3` at p=16, cond ~ 3e6).
        for (p, r_ext) in [
            (
                64_usize,
                (0..=64).map(|k| 0.99_f64.powi(k)).collect::<Vec<_>>(),
            ),
            (
                16_usize,
                (0..=16)
                    .map(|k| {
                        (if k == 0 { 1e-6 } else { 0.0 })
                            + 0.5 * ((k as f64) * 0.4).cos()
                            + 0.3 * ((k as f64) * 1.1).cos()
                            + 0.2 * ((k as f64) * 2.3).cos()
                    })
                    .collect::<Vec<_>>(),
            ),
        ] {
            let t_mat = build_toeplitz_mat(&r_ext[..p]);
            let chol = Cholesky::factor(t_mat.as_ref()).unwrap();
            let cond = ThinSvd::factor_thin(t_mat.as_ref())
                .unwrap()
                .condition_number();
            let rhs: Vec<f64> = (0..p).map(|i| ((i * 5 + 2) as f64 * 0.61).cos()).collect();
            let ref_sol = chol.solve(Col::from_slice(&rhs).as_ref()).unwrap();
            let got_sol = solve_symmetric_toeplitz(&r_ext[..p], &rhs).unwrap();
            let diff: Vec<f64> = (0..p).map(|i| got_sol[i] - ref_sol[i]).collect();
            let rel_err = l2_norm(&diff) / l2_norm(ref_sol.as_slice());
            assert!(
                rel_err <= 1e-12 * cond,
                "ill-conditioned p={p}: rel_err={rel_err:.3e}, cond={cond:.3e}"
            );

            let mut d_sol = vec![0.0_f64; p];
            let mut ws = Workspace::new();
            let schur = durbin_toeplitz_into(&r_ext, &mut d_sol, None, &mut ws).unwrap();
            assert!(schur > 0.0 && schur.is_finite());
            let ref_durbin = chol.solve(Col::from_slice(&r_ext[1..]).as_ref()).unwrap();
            let d_diff: Vec<f64> = (0..p).map(|i| d_sol[i] - ref_durbin[i]).collect();
            let d_rel = l2_norm(&d_diff) / l2_norm(ref_durbin.as_slice());
            assert!(
                d_rel <= 1e-12 * cond,
                "ill-conditioned durbin p={p}: d_rel={d_rel:.3e}, cond={cond:.3e}"
            );
        }
    }

    #[test]
    fn extreme_scales_subnormals_and_benign_or_fatal_underflow() {
        let base_r = [1.0, 0.5, 0.125, -0.0625];
        let base_b = [1.5, -0.75, 2.25, 0.5];
        let ref_x = solve_symmetric_toeplitz(&base_r, &base_b).unwrap();

        let mut base_d_sol = [0.0_f64; 3];
        let mut base_d_refl = [0.0_f64; 3];
        let mut ws = Workspace::new();
        let ref_schur =
            durbin_toeplitz_into(&base_r, &mut base_d_sol, Some(&mut base_d_refl), &mut ws)
                .unwrap();

        // Subnormal `r_0` (`2^-1023` and deep `64 * 2^-1074`), `1e-200`, and `1e200`.
        let scales = [
            f64::from_bits(1_u64 << 51),
            f64::from_bits(64),
            1e-200,
            1e200,
        ];
        for r_scale in scales {
            let r_scaled: Vec<f64> = base_r.iter().map(|&v| v * r_scale).collect();

            let mut d_sol = [0.0_f64; 3];
            let mut d_refl = [0.0_f64; 3];
            let schur =
                durbin_toeplitz_into(&r_scaled, &mut d_sol, Some(&mut d_refl), &mut ws).unwrap();
            for i in 0..3 {
                assert!((d_sol[i] - base_d_sol[i]).abs() <= 1e-13);
                assert!((d_refl[i] - base_d_refl[i]).abs() <= 1e-13);
            }
            let expected_schur = ref_schur * r_scale;
            assert!(
                (schur - expected_schur).abs() <= 1e-13 * expected_schur + f64::from_bits(2),
                "r_scale={r_scale:e}: schur={schur:e}, expected={expected_schur:e}"
            );

            for b_scale in scales {
                let ratio = b_scale / r_scale;
                if !ratio.is_finite() || ratio < 1e-290 || ratio > 1e290 {
                    continue;
                }
                let b_scaled: Vec<f64> = base_b.iter().map(|&v| v * b_scale).collect();
                let x = solve_symmetric_toeplitz(&r_scaled, &b_scaled).unwrap();
                for i in 0..4 {
                    let want = ref_x[i] * ratio;
                    assert!(
                        (x[i] - want).abs() <= 1e-13 * want.abs().max(1e-300),
                        "r_scale={r_scale:e}, b_scale={b_scale:e}, i={i}: got {:e} vs {:e}",
                        x[i],
                        want
                    );
                }
            }
        }

        // Benign intermediate `-x_0 * r_1 = -1e-400 -> 0.0` in alpha_2 succeeds cleanly!
        let r_tiny_off = [1.0, 1e-200, 0.0, 0.0];
        let x_tiny = solve_symmetric_toeplitz(&r_tiny_off[..3], &[1.0, 2.0, 3.0]).unwrap();
        assert!((x_tiny[0] - 1.0).abs() <= 1e-15);
        assert!((x_tiny[1] - 2.0).abs() <= 1e-15);
        assert!((x_tiny[2] - 3.0).abs() <= 1e-15);
        let mut d_tiny = [0.0_f64; 3];
        let e_tiny = durbin_toeplitz_into(&r_tiny_off, &mut d_tiny, None, &mut ws).unwrap();
        assert!((e_tiny - 1.0).abs() <= 1e-15);

        // Zero RHS returns exact zeros after validating SPD.
        let x_zero = solve_symmetric_toeplitz(&base_r, &[0.0; 4]).unwrap();
        assert_eq!(x_zero.as_slice(), &[0.0; 4]);

        // Genuine full-vector solution underflow or overflow fails closed without mutating `out`.
        let mut sentinel = [77.0_f64; 2];
        let sentinel_bits = bits_vec(&sentinel);
        assert!(matches!(
            solve_symmetric_toeplitz_into(
                &[1e300, 0.0],
                &[1e-300, -1e-300],
                &mut sentinel,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&sentinel), sentinel_bits);

        assert!(matches!(
            solve_symmetric_toeplitz_into(&[1e-300, 0.0], &[1e300, -1e300], &mut sentinel, &mut ws,),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(bits_vec(&sentinel), sentinel_bits);
    }

    #[test]
    fn wide_dynamic_range_rhs_preserves_components_bits_and_fails_closed_above_span() {
        use crate::scale_by_pow2_exp;

        let pow2 = |e: i32| scale_by_pow2_exp(1.0, e);
        let mut ws = Workspace::new();

        // 1. Reproducer 1 (#153): `T = I_2`, `rhs = [2^600, 2^-600]` -> exact `[2^600, 2^-600]`
        // (1,200-binade span must not flush `rhs[1]` to zero!).
        let rhs_1200 = [pow2(600), pow2(-600)];
        let sol_1200 = solve_symmetric_toeplitz(&[1.0, 0.0], &rhs_1200).unwrap();
        assert_eq!(sol_1200[0].to_bits(), rhs_1200[0].to_bits());
        assert_eq!(sol_1200[1].to_bits(), rhs_1200[1].to_bits());

        // 2. Reproducer 2 (#153): `T = I_2`, `rhs = [2^520, (1 + EPSILON) * 2^-515]` -> exact
        // 53-bit significand preservation (1,035-binade span must not enter subnormals!).
        let rhs_bits = [pow2(520), (1.0 + f64::EPSILON) * pow2(-515)];
        let sol_bits = solve_symmetric_toeplitz(&[1.0, 0.0], &rhs_bits).unwrap();
        assert_eq!(sol_bits[0].to_bits(), rhs_bits[0].to_bits());
        assert_eq!(sol_bits[1].to_bits(), rhs_bits[1].to_bits());

        // 3. Coupled `2x2` (`[1.0, 0.5]`) and `4x4` (`[1.0, 0.0, 0.5, 0.0]`) wide-range `rhs`:
        let sol_c2 = solve_symmetric_toeplitz(&[1.0, 0.5], &rhs_1200).unwrap();
        assert!((sol_c2[0] / ((4.0 / 3.0) * pow2(600)) - 1.0).abs() <= 1e-15);
        assert!((sol_c2[1] / ((-2.0 / 3.0) * pow2(600)) - 1.0).abs() <= 1e-15);

        let x1_exact = (1.0 + f64::EPSILON) * pow2(-500);
        let rhs_c4 = [pow2(500), x1_exact, pow2(499), 0.5 * x1_exact];
        let sol_c4 = solve_symmetric_toeplitz(&[1.0, 0.0, 0.5, 0.0], &rhs_c4).unwrap();
        assert_eq!(sol_c4[0].to_bits(), pow2(500).to_bits());
        assert_eq!(sol_c4[1].to_bits(), x1_exact.to_bits());
        assert_eq!(sol_c4[2], 0.0);
        assert_eq!(sol_c4[3], 0.0);

        // 4. `> 1,982`-binade spans that would lose input bits or subnormal division precision
        // fail closed with `NumericalInstability` while preserving `out` bitwise!
        let mut out_guard = [31.0_f64, -17.0];
        let guard_before = bits_vec(&out_guard);
        for (r_col, bad_rhs) in [
            ([1.0, 0.0], [pow2(1000), (1.0 + f64::EPSILON) * pow2(-1000)]),
            ([1.0, 0.0], [f64::MAX, f64::from_bits(1)]),
            ([0.75, 0.0], [pow2(1000), pow2(-1000)]),
        ] {
            let err = solve_symmetric_toeplitz_into(&r_col, &bad_rhs, &mut out_guard, &mut ws)
                .unwrap_err();
            assert!(
                matches!(err, Error::NumericalInstability { .. }),
                "expected NumericalInstability for r={r_col:?}, rhs={bad_rhs:?}, got {err:?}"
            );
            assert_eq!(bits_vec(&out_guard), guard_before);
        }

        // Non-SPD `first_col` still takes precedence over wide-range lossy `rhs`!
        assert!(matches!(
            solve_symmetric_toeplitz_into(
                &[1.0, 1.5],
                &[pow2(1000), (1.0 + f64::EPSILON) * pow2(-1000)],
                &mut out_guard,
                &mut ws,
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));
        assert_eq!(bits_vec(&out_guard), guard_before);
    }

    #[test]
    fn non_spd_dimension_mismatch_and_non_finite_fail_closed_preserving_outputs() {
        let mut ws = Workspace::new();

        // Non-SPD matrices at pivot_index 0, 1, and 2 (where 2x2 is SPD `[1, 0.8]` but 3x3
        // `[1, 0.8, 0.1]` has `k_2 = -1.5` and `det < 0`), preserving caller outputs bitwise.
        for (bad_r, expected_pivot) in [
            (&[0.0, 0.0][..], 0_usize),
            (&[-1.0, 0.0][..], 0),
            (&[1.0, 1.5][..], 1),
            (&[1.0, -1.5][..], 1),
            (&[1.0, 1.0][..], 1),
            (&[1.0, -1.0][..], 1),
            (&[1e-300, 1e300][..], 1),
            (&[1.0, 0.8, 0.1][..], 2),
        ] {
            let n = bad_r.len();
            let mut out = vec![42.0_f64; n];
            let out_before = bits_vec(&out);
            let rhs_ones = vec![1.0_f64; n];
            let err =
                solve_symmetric_toeplitz_into(bad_r, &rhs_ones, &mut out, &mut ws).unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::NotPositiveDefinite { pivot_index, pivot_value }
                        if pivot_index == expected_pivot && pivot_value <= 0.0 && pivot_value.is_finite()
                ),
                "bad_r={bad_r:?}: got {err:?}"
            );
            assert_eq!(bits_vec(&out), out_before);

            // Zero RHS still checks and rejects non-SPD `first_col`!
            let rhs_zeros = vec![0.0_f64; n];
            assert!(matches!(
                solve_symmetric_toeplitz_into(bad_r, &rhs_zeros, &mut out, &mut ws),
                Err(Error::NotPositiveDefinite { pivot_index, .. }) if pivot_index == expected_pivot
            ));
            assert_eq!(bits_vec(&out), out_before);

            let mut d_sol = vec![13.0_f64; n - 1];
            let mut d_refl = vec![29.0_f64; n - 1];
            let sol_before = bits_vec(&d_sol);
            let refl_before = bits_vec(&d_refl);
            let d_err =
                durbin_toeplitz_into(bad_r, &mut d_sol, Some(&mut d_refl), &mut ws).unwrap_err();
            assert!(matches!(
                d_err,
                Error::NotPositiveDefinite { pivot_index, .. } if pivot_index == expected_pivot
            ));
            assert_eq!(bits_vec(&d_sol), sol_before);
            assert_eq!(bits_vec(&d_refl), refl_before);
        }

        // Empty `first_col` -> InvalidInput.
        assert!(matches!(
            solve_symmetric_toeplitz(&[], &[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            durbin_toeplitz_into(&[], &mut [], None, &mut ws),
            Err(Error::InvalidInput { .. })
        ));

        // Dimension mismatches -> DimensionMismatch without mutating outputs.
        let mut out2 = [5.0_f64; 2];
        let out2_before = bits_vec(&out2);
        assert!(matches!(
            solve_symmetric_toeplitz_into(&[1.0, 0.2], &[1.0], &mut out2, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            solve_symmetric_toeplitz_into(&[1.0, 0.2, 0.1], &[1.0; 3], &mut out2, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            durbin_toeplitz_into(&[1.0, 0.2], &mut out2, None, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut bad_refl = [9.0_f64; 3];
        assert!(matches!(
            durbin_toeplitz_into(&[1.0, 0.2, 0.1], &mut out2, Some(&mut bad_refl), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(bits_vec(&out2), out2_before);

        // Non-finite inputs -> NonFiniteInput at earliest index, preserving outputs.
        assert_eq!(
            solve_symmetric_toeplitz_into(&[1.0, f64::NAN], &[1.0, 2.0], &mut out2, &mut ws),
            Err(Error::NonFiniteInput {
                name: "first_col".to_owned(),
                index: 1,
            })
        );
        assert_eq!(
            solve_symmetric_toeplitz_into(&[1.0, 0.2], &[f64::INFINITY, 2.0], &mut out2, &mut ws),
            Err(Error::NonFiniteInput {
                name: "rhs".to_owned(),
                index: 0,
            })
        );
        assert_eq!(
            durbin_toeplitz_into(&[f64::NAN, 0.2, 0.1], &mut out2, None, &mut ws),
            Err(Error::NonFiniteInput {
                name: "first_col".to_owned(),
                index: 0,
            })
        );
        assert_eq!(bits_vec(&out2), out2_before);

        // Overflowing workspace byte queries fail closed with AllocationFailed.
        assert!(matches!(
            symmetric_toeplitz_workspace_bytes(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ));
        assert!(matches!(
            durbin_toeplitz_workspace_bytes(usize::MAX),
            Err(Error::AllocationFailed { .. })
        ));
    }

    #[test]
    fn odd_and_simd_boundary_orders_match_dense_cholesky_with_zero_workspace_growth() {
        let modes: [(f64, f64, f64); 5] = [
            (0.38, 0.84, 0.41),
            (0.24, 0.73, 1.19),
            (0.18, 0.89, 2.07),
            (0.12, 0.58, 2.69),
            (0.08, 0.00, 0.00),
        ];
        for &n in &[1_usize, 2, 3, 7, 15, 17, 31, 33, 63, 65, 100, 300] {
            let r_ext: Vec<f64> = (0..=n)
                .map(|k| {
                    modes
                        .iter()
                        .map(|&(w, rho, theta)| w * rho.powi(k as i32) * ((k as f64) * theta).cos())
                        .sum()
                })
                .collect();
            let r_n = &r_ext[..n];
            let rhs: Vec<f64> = (0..n)
                .map(|i| (((i + 1) * 11) as f64 * 0.37).sin() + 0.45 * ((i as f64) * 0.83).cos())
                .collect();

            let t_mat = build_toeplitz_mat(r_n);
            let chol = Cholesky::factor(t_mat.as_ref()).unwrap();
            let cond = if n <= 65 {
                ThinSvd::factor_thin(t_mat.as_ref())
                    .unwrap()
                    .condition_number()
            } else {
                // Spectral density is bounded below by the white-noise mode weight 0.08 and above
                // by sum_i w_i (1 + rho_i) / (1 - rho_i) < 16 => kappa_2(T_n) < 200 for all n.
                200.0
            };
            let ref_sol = chol.solve(Col::from_slice(&rhs).as_ref()).unwrap();

            let mut ws =
                Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(n).unwrap())
                    .unwrap();
            let cap = ws.capacity_bytes();
            let mut got_sol = vec![-1.0_f64; n];
            for _ in 0..3 {
                solve_symmetric_toeplitz_into(r_n, &rhs, &mut got_sol, &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), cap, "solve workspace grew at n={n}");
            }
            let owned_sol = solve_symmetric_toeplitz(r_n, &rhs).unwrap();
            assert_eq!(bits_vec(&got_sol), bits_vec(owned_sol.as_slice()));

            let diff: Vec<f64> = (0..n).map(|i| got_sol[i] - ref_sol[i]).collect();
            let rel_err = l2_norm(&diff) / l2_norm(ref_sol.as_slice());
            assert!(
                rel_err <= 1e-12 * cond,
                "solve n={n}: rel_err={rel_err:.3e}, cond={cond:.3e}"
            );

            // Direct backward residual ||T x - b||_2 / ||b||_2.
            let resid: Vec<f64> = (0..n)
                .map(|i| {
                    let mut acc = -rhs[i];
                    for j in 0..n {
                        acc += r_n[i.abs_diff(j)] * got_sol[j];
                    }
                    acc
                })
                .collect();
            let rel_resid = l2_norm(&resid) / l2_norm(&rhs);
            assert!(
                rel_resid <= 1e-12 * cond,
                "residual n={n}: rel_resid={rel_resid:.3e}, cond={cond:.3e}"
            );

            let mut d_ws =
                Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(n).unwrap())
                    .unwrap();
            let d_cap = d_ws.capacity_bytes();
            let mut d_sol = vec![-1.0_f64; n];
            let mut d_refl = vec![-1.0_f64; n];
            let schur =
                durbin_toeplitz_into(&r_ext, &mut d_sol, Some(&mut d_refl), &mut d_ws).unwrap();
            assert_eq!(
                d_ws.capacity_bytes(),
                d_cap,
                "durbin workspace grew at n={n}"
            );
            let mut d_sol_none = vec![-2.0_f64; n];
            let schur_none =
                durbin_toeplitz_into(&r_ext, &mut d_sol_none, None, &mut d_ws).unwrap();
            assert_eq!(d_ws.capacity_bytes(), d_cap);
            assert_eq!(bits_vec(&d_sol), bits_vec(&d_sol_none));
            assert_eq!(schur.to_bits(), schur_none.to_bits());
            assert!(schur > 0.0 && schur.is_finite());
            assert!(d_refl.iter().all(|&km| km.abs() < 1.0));

            let ref_durbin = chol.solve(Col::from_slice(&r_ext[1..]).as_ref()).unwrap();
            let d_diff: Vec<f64> = (0..n).map(|i| d_sol[i] - ref_durbin[i]).collect();
            let d_rel = l2_norm(&d_diff) / l2_norm(ref_durbin.as_slice()).max(1e-30);
            assert!(
                d_rel <= 1e-12 * cond,
                "durbin n={n}: d_rel={d_rel:.3e}, cond={cond:.3e}"
            );
        }
    }

    #[test]
    fn near_singular_high_cancellation_toeplitz_triggers_certified_fallback() {
        // 1. Super-smooth Gaussian Toeplitz + 1e-9 ridge (`kappa ~ 1e9`), forcing ~9 digits of
        // outer cancellation in `r_m - <x_rev, r>` across 16-lane SIMD boundaries (`n = 17, 24, 33`).
        for &n in &[17_usize, 24, 33] {
            let r_ext: Vec<f64> = (0..=n)
                .map(|k| (-0.08 * (k as f64).powi(2)).exp() + if k == 0 { 1e-9 } else { 0.0 })
                .collect();
            let r_n = &r_ext[..n];
            let t_mat = build_toeplitz_mat(r_n);
            let cond = ThinSvd::factor_thin(t_mat.as_ref())
                .unwrap()
                .condition_number();
            assert!(cond > 1e7, "expected high condition number, got {cond:.3e}");
            let chol = Cholesky::factor(t_mat.as_ref()).unwrap();

            // Planted multi-component solution so forward error is known independent of Cholesky.
            let x_true: Vec<f64> = (0..n)
                .map(|i| ((i * 7 + 3) as f64 * 0.53).cos() + 0.2 * (-1.0_f64).powi(i as i32))
                .collect();
            let rhs: Vec<f64> = (0..n)
                .map(|i| (0..n).map(|j| r_n[i.abs_diff(j)] * x_true[j]).sum())
                .collect();

            let mut ws =
                Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(n).unwrap())
                    .unwrap();
            let cap = ws.capacity_bytes();
            let mut got = vec![0.0_f64; n];
            solve_symmetric_toeplitz_into(r_n, &rhs, &mut got, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), cap);

            let err_true: Vec<f64> = (0..n).map(|i| got[i] - x_true[i]).collect();
            let rel_err = l2_norm(&err_true) / l2_norm(&x_true);
            assert!(
                rel_err <= 1e-12 * cond,
                "Gaussian Toeplitz n={n}: rel_err={rel_err:.3e}, cond={cond:.3e}"
            );

            let mut d_ws =
                Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(n).unwrap())
                    .unwrap();
            let d_cap = d_ws.capacity_bytes();
            let mut d_sol = vec![0.0_f64; n];
            let mut d_refl = vec![0.0_f64; n];
            let schur =
                durbin_toeplitz_into(&r_ext, &mut d_sol, Some(&mut d_refl), &mut d_ws).unwrap();
            assert_eq!(d_ws.capacity_bytes(), d_cap);
            assert!(schur > 0.0 && schur.is_finite());
            assert!(d_refl.iter().all(|&km| km.abs() < 1.0));
            let ref_durbin = chol.solve(Col::from_slice(&r_ext[1..]).as_ref()).unwrap();
            let d_diff: Vec<f64> = (0..n).map(|i| d_sol[i] - ref_durbin[i]).collect();
            let d_rel = l2_norm(&d_diff) / l2_norm(ref_durbin.as_slice());
            assert!(
                d_rel <= 1e-12 * cond,
                "Gaussian Durbin n={n}: d_rel={d_rel:.3e}, cond={cond:.3e}"
            );
        }

        // 2. Near-singular geometric correlation `r_k = (1 - 1e-8)^k` across odd sizes, verified
        // against the exact closed-form tridiagonal inverse of an AR(1) covariance matrix.
        let eps = 1e-8_f64;
        let rho = 1.0 - eps;
        let one_minus_rho2 = eps * (2.0 - eps);
        for &n in &[3_usize, 15, 17, 33] {
            let r_ext: Vec<f64> = (0..=n).map(|k| rho.powi(k as i32)).collect();
            let rhs: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.71).sin()).collect();
            let cond = ThinSvd::factor_thin(build_toeplitz_mat(&r_ext[..n]).as_ref())
                .unwrap()
                .condition_number();

            let x_exact: Vec<f64> = (0..n)
                .map(|i| {
                    let diag = if i == 0 || i == n - 1 {
                        1.0
                    } else {
                        1.0 + rho * rho
                    };
                    let left = if i > 0 { -rho * rhs[i - 1] } else { 0.0 };
                    let right = if i + 1 < n { -rho * rhs[i + 1] } else { 0.0 };
                    (diag * rhs[i] + left + right) / one_minus_rho2
                })
                .collect();

            let got = solve_symmetric_toeplitz(&r_ext[..n], &rhs).unwrap();
            let diff: Vec<f64> = (0..n).map(|i| got[i] - x_exact[i]).collect();
            let rel_err = l2_norm(&diff) / l2_norm(&x_exact);
            assert!(
                rel_err <= 1e-12 * cond,
                "near-singular AR(1) n={n}: rel_err={rel_err:.3e}, cond={cond:.3e}"
            );

            let mut d_sol = vec![0.0_f64; n];
            let mut d_refl = vec![0.0_f64; n];
            let mut ws = Workspace::new();
            let schur =
                durbin_toeplitz_into(&r_ext, &mut d_sol, Some(&mut d_refl), &mut ws).unwrap();
            assert!((d_refl[0] - rho).abs() <= 1e-14);
            assert!((schur - one_minus_rho2).abs() <= 1e-12 * cond * one_minus_rho2);
        }

        // 3. Borderline SPD vs non-SPD boundary at step `m = 2` and `n = 17` (equicorrelated
        // `(1 - delta) * 1*1^T + delta * I`).
        let mut ws = Workspace::new();
        let delta = 2.0_f64.powi(-36);
        let n_eq = 17_usize;
        let r_eq: Vec<f64> = (0..=n_eq)
            .map(|k| if k == 0 { 1.0 } else { 1.0 - delta })
            .collect();
        let rhs_ones = vec![1.0_f64; n_eq];
        let x_eq = solve_symmetric_toeplitz(&r_eq[..n_eq], &rhs_ones).unwrap();
        let want_entry = 1.0 / (delta + (n_eq as f64) * (1.0 - delta));
        for &xi in x_eq.as_slice() {
            assert!((xi - want_entry).abs() <= 1e-11 * (1.0 / delta) * want_entry);
        }

        // Exact rank-1 singular `delta = 0` (`first_col = [1.0; 17]`) and exact `m = 2` boundary
        // `[1.0, 0.75, 0.125]` (`1.0 - 2 * 0.75^2 = -0.125 -> r_2 = 0.125` gives `k_2 = -1.0`)
        // fail closed with `NotPositiveDefinite` while leaving outputs untouched.
        let mut guard = [19.0_f64; 3];
        let guard_bits = bits_vec(&guard);
        assert!(matches!(
            solve_symmetric_toeplitz_into(&[1.0, 0.75, 0.125], &[1.0; 3], &mut guard, &mut ws),
            Err(Error::NotPositiveDefinite { pivot_index: 2, .. })
        ));
        assert_eq!(bits_vec(&guard), guard_bits);
        let barely_spd_r2 = 0.125 + 2.0_f64.powi(-44);
        solve_symmetric_toeplitz_into(&[1.0, 0.75, barely_spd_r2], &[1.0; 3], &mut guard, &mut ws)
            .unwrap();
        assert!(guard.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn extreme_scales_1e_minus_300_and_1e300_across_vectorized_orders() {
        for &n in &[17_usize, 33] {
            let base_r: Vec<f64> = (0..=n)
                .map(|k| 0.65_f64.powi(k as i32) * ((k as f64) * 0.5).cos())
                .collect();
            let base_b: Vec<f64> = (0..n)
                .map(|i| (((i + 2) * 5) as f64 * 0.31).sin() - 0.4)
                .collect();
            let ref_x = solve_symmetric_toeplitz(&base_r[..n], &base_b).unwrap();

            let mut d_ws =
                Workspace::with_capacity_bytes(durbin_toeplitz_workspace_bytes(n).unwrap())
                    .unwrap();
            let d_cap = d_ws.capacity_bytes();
            let mut ref_d_sol = vec![0.0_f64; n];
            let mut ref_d_refl = vec![0.0_f64; n];
            let ref_schur =
                durbin_toeplitz_into(&base_r, &mut ref_d_sol, Some(&mut ref_d_refl), &mut d_ws)
                    .unwrap();

            let mut s_ws =
                Workspace::with_capacity_bytes(symmetric_toeplitz_workspace_bytes(n).unwrap())
                    .unwrap();
            let s_cap = s_ws.capacity_bytes();

            for &r_scale in &[1e-300_f64, 1.0, 1e300] {
                let r_scaled: Vec<f64> = base_r.iter().map(|&v| v * r_scale).collect();
                let mut d_sol = vec![0.0_f64; n];
                let mut d_refl = vec![0.0_f64; n];
                let schur =
                    durbin_toeplitz_into(&r_scaled, &mut d_sol, Some(&mut d_refl), &mut d_ws)
                        .unwrap();
                assert_eq!(d_ws.capacity_bytes(), d_cap);
                for i in 0..n {
                    assert!((d_sol[i] - ref_d_sol[i]).abs() <= 1e-13);
                    assert!((d_refl[i] - ref_d_refl[i]).abs() <= 1e-13);
                }
                let want_schur = ref_schur * r_scale;
                assert!((schur - want_schur).abs() <= 1e-13 * want_schur);

                for &b_scale in &[1e-300_f64, 1.0, 1e300] {
                    let b_scaled: Vec<f64> = base_b.iter().map(|&v| v * b_scale).collect();
                    let ratio = b_scale / r_scale;
                    if !ratio.is_finite() || ratio == 0.0 {
                        let mut sentinel = vec![-42.0_f64; n];
                        let sentinel_bits = bits_vec(&sentinel);
                        assert!(matches!(
                            solve_symmetric_toeplitz_into(
                                &r_scaled[..n],
                                &b_scaled,
                                &mut sentinel,
                                &mut s_ws,
                            ),
                            Err(Error::NumericalInstability { .. })
                        ));
                        assert_eq!(bits_vec(&sentinel), sentinel_bits);
                        assert_eq!(s_ws.capacity_bytes(), s_cap);
                        continue;
                    }
                    let mut x = vec![0.0_f64; n];
                    solve_symmetric_toeplitz_into(&r_scaled[..n], &b_scaled, &mut x, &mut s_ws)
                        .unwrap();
                    assert_eq!(s_ws.capacity_bytes(), s_cap);
                    for i in 0..n {
                        let want = ref_x[i] * ratio;
                        assert!(
                            (x[i] - want).abs() <= 1e-12 * want.abs().max(1e-305),
                            "n={n}, r_scale={r_scale:e}, b_scale={b_scale:e}, i={i}: got {:e} vs {:e}",
                            x[i],
                            want
                        );
                    }
                }
            }
        }
    }
}
