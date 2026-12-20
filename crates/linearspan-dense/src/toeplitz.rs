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
//! finite `f64` range, evaluate reflection numerators with compensated inner products, and leave
//! caller output buffers unmodified on any error.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::compensated_dot;
use linearspan_core::exact::scaled_triple_sum;
use linearspan_core::{Col, Error, Result, Workspace, validate_finite_slice_named};

use crate::{ilog2_floor_pos, scale_by_pow2_exp};

/// Evaluate a compensated inner product on already-validated finite slices, allowing exact
/// mathematical sums smaller than $2^{-1075}$ to round cleanly to `0.0` while still failing
/// closed with [`Error::NumericalInstability`] on genuine overflow beyond `f64::MAX`.
#[inline]
fn dot_allow_underflow_to_zero(a: &[f64], b: &[f64]) -> Result<f64> {
    match compensated_dot(a, b) {
        Ok(val) => Ok(val),
        Err(Error::NumericalInstability { detail }) => {
            let (mant, exp) = scaled_triple_sum(a.iter().zip(b).map(|(&x, &y)| [x, y, 1.0]))?;
            let rounded = scale_by_pow2_exp(mant, exp);
            if rounded.is_finite() {
                Ok(rounded)
            } else {
                Err(Error::NumericalInstability { detail })
            }
        }
        Err(e) => Err(e),
    }
}

/// Compute a non-positive finite diagnostic Schur complement value in the caller's original units
/// when step `m` fails positive definiteness (`|alpha_m| >= e_prev`).
#[cold]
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

/// Execute step `m` (`1 <= m <= p`) of Durbin's recursion on power-of-two equilibrated inputs:
/// scales `r_orig[m]` into `r_scaled[m]`, computes reflection scalar $k_m = \alpha_m / e_{m-1}$
/// and updated Schur complement $e_m = e_{m-1} (1 - k_m^2)$, certifies $|k_m| < 1$ and $e_m > 0$,
/// and updates `x[0..m]` in place to $T_m^{-1} [r_1, \dots, r_m]^\top$.
fn durbin_step(
    m: usize,
    r_orig: &[f64],
    r_shift: i32,
    e_prev: f64,
    r_scaled: &mut [f64],
    x: &mut [f64],
    dot_work: &mut [f64],
) -> Result<(f64, f64)> {
    let rm_scaled = scale_by_pow2_exp(r_orig[m], r_shift);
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

    let alpha_m = if m == 1 {
        rm_scaled
    } else {
        for (dst, &xj) in dot_work[..m - 1].iter_mut().zip(x[..m - 1].iter().rev()) {
            *dst = -xj;
        }
        dot_work[m - 1] = 1.0;
        dot_allow_underflow_to_zero(&dot_work[..m], &r_scaled[1..=m])?
    };

    if alpha_m.abs() >= e_prev {
        return Err(Error::NotPositiveDefinite {
            pivot_index: m,
            pivot_value: failed_schur_pivot(e_prev, alpha_m, -r_shift),
        });
    }

    let k_m = alpha_m / e_prev;
    let one_minus_k2 = if k_m.abs() >= 0.5 {
        // Exact Sterbenz subtraction on the cancelling factor (`1 - k_m` or `1 + k_m`).
        (1.0 - k_m) * (1.0 + k_m)
    } else {
        with_fma(
            #[inline(always)]
            || (-k_m).mul_add(k_m, 1.0),
        )
    };
    let e_next = e_prev * one_minus_k2;
    if k_m.abs() >= 1.0 || one_minus_k2 <= 0.0 || e_next <= 0.0 || !e_next.is_finite() {
        return Err(Error::NotPositiveDefinite {
            pivot_index: m,
            pivot_value: failed_schur_pivot(e_prev, alpha_m, -r_shift),
        });
    }

    if m == 1 {
        x[0] = k_m;
    } else {
        with_fma(
            #[inline(always)]
            || {
                let half = (m - 1) / 2;
                for j in 0..half {
                    let rev = m - 2 - j;
                    let xj = x[j];
                    let xrev = x[rev];
                    x[j] = (-k_m).mul_add(xrev, xj);
                    x[rev] = (-k_m).mul_add(xj, xrev);
                }
                if (m - 1) % 2 == 1 {
                    let xm = x[half];
                    x[half] = (-k_m).mul_add(xm, xm);
                }
                x[m - 1] = k_m;
            },
        );
        if x[..m].iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: format!("Durbin recursion overflowed finite f64 at step {m}"),
            });
        }
    }

    Ok((k_m, e_next))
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
    let (dot_work, _) = frame.try_alloc::<f64>(p)?;

    let r0_scaled = scale_by_pow2_exp(r0, r_shift);
    r_scaled[0] = r0_scaled;
    let mut e = r0_scaled;

    for m in 1..=p {
        let (k_m, e_next) = durbin_step(m, first_col, r_shift, e, r_scaled, x_work, dot_work)?;
        k_work[m - 1] = k_m;
        e = e_next;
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
    let (u_work, frame) = frame.try_alloc::<f64>(n)?;
    let (x_work, frame) = frame.try_alloc::<f64>(n - 1)?;
    let (dot_work, _) = frame.try_alloc::<f64>(n)?;

    let r0_scaled = scale_by_pow2_exp(r0, r_shift);
    r_scaled[0] = r0_scaled;
    r_scaled[n] = 0.0;
    let mut rhs_lost_bits = false;
    if has_nonzero_rhs {
        for (dst, &bi) in b_scaled.iter_mut().zip(rhs.iter()) {
            let scaled = scale_by_pow2_exp(bi, b_shift);
            if !scaled.is_finite() || scale_by_pow2_exp(scaled, -b_shift) != bi {
                rhs_lost_bits = true;
            }
            *dst = scaled;
        }
        if !rhs_lost_bits {
            u_work[0] = b_scaled[0] / r0_scaled;
        }
    }
    let active_rhs = has_nonzero_rhs && !rhs_lost_bits;

    let mut e = r0_scaled;
    for m in 1..n {
        let (_, e_next) = durbin_step(m, first_col, r_shift, e, r_scaled, x_work, dot_work)?;
        e = e_next;

        if active_rhs {
            for (dst, &uj) in dot_work[..m].iter_mut().zip(u_work[..m].iter().rev()) {
                *dst = -uj;
            }
            dot_work[m] = 1.0;

            let saved = r_scaled[m + 1];
            r_scaled[m + 1] = b_scaled[m];
            let beta_res = dot_allow_underflow_to_zero(&dot_work[..=m], &r_scaled[1..=m + 1]);
            r_scaled[m + 1] = saved;
            let beta_m = beta_res?;

            let mu_m = beta_m / e;
            if !mu_m.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "solve_symmetric_toeplitz_into Levinson step {m} overflowed finite f64"
                    ),
                });
            }
            with_fma(
                #[inline(always)]
                || {
                    for (uj, &x_rev) in u_work[..m].iter_mut().zip(x_work[..m].iter().rev()) {
                        *uj = (-mu_m).mul_add(x_rev, *uj);
                    }
                    u_work[m] = mu_m;
                },
            );
            if u_work[..=m].iter().any(|v| !v.is_finite()) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "solve_symmetric_toeplitz_into intermediate solution overflowed at step {m}"
                    ),
                });
            }
        }
    }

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
    for slot in u_work.iter_mut() {
        let u_val = *slot;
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
        *slot = restored;
    }
    if !any_nonzero {
        return Err(Error::NumericalInstability {
            detail: "solve_symmetric_toeplitz_into nonzero rhs underflowed entirely to zero"
                .to_owned(),
        });
    }

    out.copy_from_slice(u_work);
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
}
