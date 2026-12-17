//! Matrix products (Kronecker, Khatri–Rao), discrete-time Lyapunov and Sylvester equation
//! solvers, and Sherman–Morrison–Woodbury low-rank inverse updates.
//!
//! - [`solve_discrete_lyapunov_into`] runs Smith's quadratically convergent doubling algorithm
//!   inside a caller-supplied [`Workspace`] with strictly `0` heap allocations after warm-up,
//!   bitwise-symmetrizes solutions for symmetric $Q$, and fails closed with
//!   [`Error::ConvergenceFailure`] whenever $\rho(A) \ge 1$.
//! - [`solve_discrete_sylvester`] combines norm-balanced Smith doubling with an exact Kronecker
//!   [`Lu`] fallback for general invertible systems with $m n \le 512$.
//! - [`woodbury_update`] evaluates $(A + U C V)^{-1}$ via BLAS-3 [`linearspan_blas::gemm_into`]
//!   and [`Lu`] factorization of the $k \times k$ capacitance matrix.

use linearspan_blas::{gemm_into, gemv_into, gemv_t_into, symmetrize_in_place};
use linearspan_core::{
    Col, Error, Mat, MatMut, MatRef, Par, Result, Workspace, auto_gemm_par, frobenius_norm,
    validate_finite_mat_named,
};

use crate::lu::Lu;
use crate::{ilog2_floor_pos, scale_by_pow2_exp, validate_non_empty_square_mat};

const MAX_DOUBLING_ITER: usize = 100;
const MAX_KRON_FALLBACK_DIM: usize = 512;
const LYAPUNOV_BLAS3_THRESHOLD: usize = 64;

/// Compute the Kronecker product $A \otimes B$ into `out` with strictly `0` heap allocations.
///
/// For $A \in \mathbb{R}^{m_1 \times n_1}$ and $B \in \mathbb{R}^{m_2 \times n_2}$, writes the
/// $(m_1 m_2) \times (n_1 n_2)$ block matrix with $(i_1, j_1)$-th block $A_{i_1, j_1} B$.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if output dimensions overflow `usize`,
/// [`Error::DimensionMismatch`] if `out.shape() != (a.nrows() * b.nrows(), a.ncols() * b.ncols())`,
/// or [`Error::NonFiniteInput`] if `a` or `b` contains non-finite values.
pub fn kronecker_into(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
) -> Result<()> {
    let m1 = a.nrows();
    let n1 = a.ncols();
    let m2 = b.nrows();
    let n2 = b.ncols();
    let out_rows = m1.checked_mul(m2).ok_or_else(|| Error::InvalidInput {
        detail: format!("kronecker output rows ({m1} * {m2}) overflow usize"),
    })?;
    let out_cols = n1.checked_mul(n2).ok_or_else(|| Error::InvalidInput {
        detail: format!("kronecker output cols ({n1} * {n2}) overflow usize"),
    })?;
    if out.nrows() != out_rows {
        return Err(Error::DimensionMismatch {
            context: "kronecker_into output rows".to_owned(),
            expected: out_rows,
            actual: out.nrows(),
        });
    }
    if out.ncols() != out_cols {
        return Err(Error::DimensionMismatch {
            context: "kronecker_into output cols".to_owned(),
            expected: out_cols,
            actual: out.ncols(),
        });
    }
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("b", b)?;
    if out.is_empty() {
        return Ok(());
    }

    if out.row_stride() <= out.col_stride() {
        for j1 in 0..n1 {
            let col_base = j1 * n2;
            for j2 in 0..n2 {
                let out_col = col_base + j2;
                for i1 in 0..m1 {
                    let a_val = a[(i1, j1)];
                    let row_base = i1 * m2;
                    for i2 in 0..m2 {
                        out[(row_base + i2, out_col)] = a_val * b[(i2, j2)];
                    }
                }
            }
        }
    } else {
        for i1 in 0..m1 {
            let row_base = i1 * m2;
            for i2 in 0..m2 {
                let out_row = row_base + i2;
                for j1 in 0..n1 {
                    let a_val = a[(i1, j1)];
                    let col_base = j1 * n2;
                    for j2 in 0..n2 {
                        out[(out_row, col_base + j2)] = a_val * b[(i2, j2)];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compute the Kronecker product $A \otimes B$, returning a newly allocated 64-byte aligned
/// column-major [`Mat<f64>`].
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if output dimensions overflow `usize`,
/// [`Error::NonFiniteInput`] if `a` or `b` contains non-finite values, or
/// [`Error::AllocationFailed`] on allocation failure.
pub fn kronecker(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let out_rows = a
        .nrows()
        .checked_mul(b.nrows())
        .ok_or_else(|| Error::InvalidInput {
            detail: format!(
                "kronecker output rows ({} * {}) overflow usize",
                a.nrows(),
                b.nrows()
            ),
        })?;
    let out_cols = a
        .ncols()
        .checked_mul(b.ncols())
        .ok_or_else(|| Error::InvalidInput {
            detail: format!(
                "kronecker output cols ({} * {}) overflow usize",
                a.ncols(),
                b.ncols()
            ),
        })?;
    let mut out = Mat::<f64>::try_zeros(out_rows, out_cols)?;
    kronecker_into(a, b, out.as_mut())?;
    Ok(out)
}

/// Compute the column-wise Kronecker (Khatri–Rao) product $A \odot B$ into `out` with strictly
/// `0` heap allocations.
///
/// For $A \in \mathbb{R}^{m_1 \times k}$ and $B \in \mathbb{R}^{m_2 \times k}$, column $j$ of the
/// $(m_1 m_2) \times k$ output is $A_{:, j} \otimes B_{:, j}$.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.ncols() != b.ncols()` or `out` has the wrong shape,
/// [`Error::InvalidInput`] if `a.nrows() * b.nrows()` overflows `usize`, or
/// [`Error::NonFiniteInput`] if `a` or `b` contains non-finite values.
pub fn khatri_rao_into(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
) -> Result<()> {
    if a.ncols() != b.ncols() {
        return Err(Error::DimensionMismatch {
            context: "khatri_rao column count".to_owned(),
            expected: a.ncols(),
            actual: b.ncols(),
        });
    }
    let m1 = a.nrows();
    let m2 = b.nrows();
    let k = a.ncols();
    let out_rows = m1.checked_mul(m2).ok_or_else(|| Error::InvalidInput {
        detail: format!("khatri_rao output rows ({m1} * {m2}) overflow usize"),
    })?;
    if out.nrows() != out_rows {
        return Err(Error::DimensionMismatch {
            context: "khatri_rao_into output rows".to_owned(),
            expected: out_rows,
            actual: out.nrows(),
        });
    }
    if out.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "khatri_rao_into output cols".to_owned(),
            expected: k,
            actual: out.ncols(),
        });
    }
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("b", b)?;
    if out.is_empty() {
        return Ok(());
    }

    for j in 0..k {
        for i1 in 0..m1 {
            let a_val = a[(i1, j)];
            let row_base = i1 * m2;
            for i2 in 0..m2 {
                out[(row_base + i2, j)] = a_val * b[(i2, j)];
            }
        }
    }
    Ok(())
}

/// Compute the column-wise Kronecker (Khatri–Rao) product $A \odot B$, returning a newly
/// allocated 64-byte aligned column-major [`Mat<f64>`].
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.ncols() != b.ncols()`, [`Error::InvalidInput`] if
/// `a.nrows() * b.nrows()` overflows `usize`, [`Error::NonFiniteInput`] if `a` or `b` contains
/// non-finite values, or [`Error::AllocationFailed`] on allocation failure.
pub fn khatri_rao(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
    if a.ncols() != b.ncols() {
        return Err(Error::DimensionMismatch {
            context: "khatri_rao column count".to_owned(),
            expected: a.ncols(),
            actual: b.ncols(),
        });
    }
    let out_rows = a
        .nrows()
        .checked_mul(b.nrows())
        .ok_or_else(|| Error::InvalidInput {
            detail: format!(
                "khatri_rao output rows ({} * {}) overflow usize",
                a.nrows(),
                b.nrows()
            ),
        })?;
    let mut out = Mat::<f64>::try_zeros(out_rows, a.ncols())?;
    khatri_rao_into(a, b, out.as_mut())?;
    Ok(out)
}

/// Returns `true` if square finite matrix `m` is symmetric within relative tolerance `1e-13`.
fn is_approximately_symmetric(m: MatRef<'_, f64>) -> Result<bool> {
    let n = m.nrows();
    if n != m.ncols() {
        return Ok(false);
    }
    let scale = frobenius_norm(m)?.max(1.0);
    let tol = 1e-13 * scale;
    for j in 0..n {
        for i in (j + 1)..n {
            if (m[(i, j)] - m[(j, i)]).abs() > tol {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Solve the discrete-time Lyapunov equation $X = A X A^\top + Q$ into `out` via Smith's
/// quadratically convergent doubling algorithm using a reusable [`Workspace`] (`0` heap
/// allocations after warm-up).
///
/// - Requires $A$ to be Schur-stable ($\rho(A) < 1$); fails closed with
///   [`Error::ConvergenceFailure`] without mutating `out` if the iteration diverges or fails to
///   converge within 100 doubling steps.
/// - Whenever `q` is symmetric (within relative tolerance `1e-13`), guarantees exact bitwise
///   symmetry `out[(i, j)].to_bits() == out[(j, i)].to_bits()`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if matrices are empty, [`Error::DimensionMismatch`] if shapes
/// are incompatible or non-square, [`Error::NonFiniteInput`] if `a` or `q` contains non-finite
/// values, [`Error::AllocationFailed`] if workspace growth fails, or
/// [`Error::ConvergenceFailure`] if $\rho(A) \ge 1$ or Smith doubling does not converge.
pub fn solve_discrete_lyapunov_into(
    a: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    _par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_non_empty_square_mat("solve_discrete_lyapunov_into A", a)?;
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_lyapunov_into Q shape".to_owned(),
            expected: n,
            actual: if q.nrows() != n { q.nrows() } else { q.ncols() },
        });
    }
    if out.nrows() != n || out.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_lyapunov_into out shape".to_owned(),
            expected: n,
            actual: if out.nrows() != n {
                out.nrows()
            } else {
                out.ncols()
            },
        });
    }
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("q", q)?;

    let q_sym = is_approximately_symmetric(q)?;
    let nn = n.checked_mul(n).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let mat_bytes = Workspace::bytes_for::<f64>(nn)?;
    let total_bytes = mat_bytes.checked_mul(5).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;

    let frame = ws.try_scope(total_bytes)?;
    let (mut a_cur_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (mut a_next_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (x_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (tmp_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (delta_buf, _) = frame.try_alloc::<f64>(nn)?;

    // Store `a_cur` / `a_next` in row-major so `gemv_into` hits SIMD dot and `a_cur` rows are
    // contiguous for `tmp * a_cur^T` and `a_cur^T * row_i(a_cur)` squaring.
    // Store `x`, `tmp`, `delta` in column-major for unit-stride column GEMV updates.
    for i in 0..n {
        let row_off = i * n;
        for j in 0..n {
            a_cur_buf[row_off + j] = a[(i, j)];
        }
    }
    for j in 0..n {
        let col_off = j * n;
        for i in 0..n {
            x_buf[col_off + i] = q[(i, j)];
        }
    }

    for iter in 0..MAX_DOUBLING_ITER {
        let a_cur_ref = MatRef::from_row_major_slice(a_cur_buf, n, n)?;

        // 1. tmp (col-major) = a_cur (row-major) * x (col-major).
        for (tmp_col, x_col) in tmp_buf.chunks_exact_mut(n).zip(x_buf.chunks_exact(n)) {
            gemv_into(0.0, tmp_col, 1.0, a_cur_ref, x_col)?;
        }

        // 2. delta (col-major) = tmp (col-major) * a_cur^T -> col j = tmp * row_j(a_cur).
        let tmp_ref = MatRef::from_col_major_slice(tmp_buf, n, n)?;
        for (delta_col, a_row) in delta_buf.chunks_exact_mut(n).zip(a_cur_buf.chunks_exact(n)) {
            gemv_into(0.0, delta_col, 1.0, tmp_ref, a_row)?;
        }

        // 3. x += delta.
        for (xv, &dv) in x_buf.iter_mut().zip(delta_buf.iter()) {
            *xv += dv;
        }

        // 4. a_next (row-major) = a_cur * a_cur -> row_i(a_next) = a_cur^T * row_i(a_cur).
        for (next_row, cur_row) in a_next_buf
            .chunks_exact_mut(n)
            .zip(a_cur_buf.chunks_exact(n))
        {
            gemv_t_into(0.0, next_row, 1.0, a_cur_ref, cur_row)?;
        }

        let x_ref = MatRef::from_col_major_slice(x_buf, n, n)?;
        let delta_ref = MatRef::from_col_major_slice(delta_buf, n, n)?;
        let a_next_ref = MatRef::from_row_major_slice(a_next_buf, n, n)?;

        let (Ok(x_norm), Ok(delta_norm), Ok(a_norm)) = (
            frobenius_norm(x_ref),
            frobenius_norm(delta_ref),
            frobenius_norm(a_next_ref),
        ) else {
            return Err(Error::ConvergenceFailure {
                algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
                iterations: iter + 1,
                detail: "iteration diverged to non-finite values (spectral radius of A >= 1)"
                    .to_owned(),
            });
        };

        core::mem::swap(&mut a_cur_buf, &mut a_next_buf);

        let delta_ok = if x_norm > 0.0 {
            delta_norm <= 1e-14 * x_norm
        } else {
            delta_norm == 0.0
        };
        if delta_ok && a_norm <= 1e-13 {
            let mut x_mut = MatMut::from_col_major_slice_mut(x_buf, n, n)?;
            if q_sym {
                symmetrize_in_place(x_mut.reborrow_mut())?;
            }
            out.copy_from(x_mut.as_ref())?;
            return Ok(());
        }
    }

    Err(Error::ConvergenceFailure {
        algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
        iterations: MAX_DOUBLING_ITER,
        detail: "exceeded maximum doubling iterations (matrix A may not be Schur-stable)"
            .to_owned(),
    })
}

/// Solve the discrete-time Lyapunov equation $X = A X A^\top + Q$, returning a newly allocated
/// 64-byte aligned column-major [`Mat<f64>`].
///
/// Uses zero-allocation `Workspace` Smith doubling for $n < 64$ and BLAS-3 `gemm_into` Smith
/// doubling for $n \ge 64$. Guarantees exact bitwise symmetry whenever `q` is symmetric.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
/// [`Error::AllocationFailed`], or [`Error::ConvergenceFailure`].
pub fn solve_discrete_lyapunov(a: MatRef<'_, f64>, q: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let n = validate_non_empty_square_mat("solve_discrete_lyapunov A", a)?;
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_lyapunov Q shape".to_owned(),
            expected: n,
            actual: if q.nrows() != n { q.nrows() } else { q.ncols() },
        });
    }
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("q", q)?;

    let par = auto_gemm_par(n, n, n);
    let mut ws = Workspace::new();

    if n < LYAPUNOV_BLAS3_THRESHOLD {
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        solve_discrete_lyapunov_into(a, q, out.as_mut(), par, &mut ws)?;
        return Ok(out);
    }

    let q_sym = is_approximately_symmetric(q)?;
    let mut a_cur = Mat::<f64>::try_zeros(n, n)?;
    a_cur.as_mut().copy_from(a)?;
    let mut a_next = Mat::<f64>::try_zeros(n, n)?;
    let mut x = Mat::<f64>::try_zeros(n, n)?;
    x.as_mut().copy_from(q)?;
    let mut tmp = Mat::<f64>::try_zeros(n, n)?;
    let mut delta = Mat::<f64>::try_zeros(n, n)?;

    for iter in 0..MAX_DOUBLING_ITER {
        gemm_into(
            0.0,
            tmp.as_mut(),
            1.0,
            a_cur.as_ref(),
            x.as_ref(),
            par,
            &mut ws,
        )?;
        gemm_into(
            0.0,
            delta.as_mut(),
            1.0,
            tmp.as_ref(),
            a_cur.as_ref().transpose(),
            par,
            &mut ws,
        )?;
        if let (Some(xs), Some(ds)) = (
            x.try_as_col_major_slice_mut(),
            delta.try_as_col_major_slice(),
        ) {
            for (xv, &dv) in xs.iter_mut().zip(ds.iter()) {
                *xv += dv;
            }
        }
        gemm_into(
            0.0,
            a_next.as_mut(),
            1.0,
            a_cur.as_ref(),
            a_cur.as_ref(),
            par,
            &mut ws,
        )?;

        let (Ok(x_norm), Ok(delta_norm), Ok(a_norm)) = (
            frobenius_norm(x.as_ref()),
            frobenius_norm(delta.as_ref()),
            frobenius_norm(a_next.as_ref()),
        ) else {
            return Err(Error::ConvergenceFailure {
                algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
                iterations: iter + 1,
                detail: "iteration diverged to non-finite values (spectral radius of A >= 1)"
                    .to_owned(),
            });
        };

        core::mem::swap(&mut a_cur, &mut a_next);

        let delta_ok = if x_norm > 0.0 {
            delta_norm <= 1e-14 * x_norm
        } else {
            delta_norm == 0.0
        };
        if delta_ok && a_norm <= 1e-13 {
            if q_sym {
                symmetrize_in_place(x.as_mut())?;
            }
            return Ok(x);
        }
    }

    Err(Error::ConvergenceFailure {
        algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
        iterations: MAX_DOUBLING_ITER,
        detail: "exceeded maximum doubling iterations (matrix A may not be Schur-stable)"
            .to_owned(),
    })
}

/// Exact Kronecker linear-system fallback for $X - A X B = C$:
/// solves $(I_{mn} - B^\top \otimes A) \operatorname{vec}(X) = \operatorname{vec}(C)$ via [`Lu`].
fn solve_discrete_sylvester_kronecker(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
) -> Result<Mat<f64>> {
    let m = a.nrows();
    let n = b.nrows();
    let mn = m * n;

    let mut sys = Mat::<f64>::try_zeros(mn, mn)?;
    kronecker_into(b.transpose(), a, sys.as_mut())?;
    if let Some(flat) = sys.try_as_col_major_slice_mut() {
        for v in flat.iter_mut() {
            *v = -*v;
        }
    }
    for i in 0..mn {
        sys[(i, i)] += 1.0;
    }

    let mut rhs = Col::<f64>::try_zeros(mn)?;
    let rhs_slice = rhs.as_mut_slice();
    for j in 0..n {
        let col_off = j * m;
        for i in 0..m {
            rhs_slice[col_off + i] = c[(i, j)];
        }
    }

    let lu = Lu::factor(sys.as_ref())?;
    let sol = lu.solve(rhs.as_ref())?;
    let mut x = Mat::<f64>::try_zeros(m, n)?;
    if let Some(x_flat) = x.try_as_col_major_slice_mut() {
        x_flat.copy_from_slice(sol.as_slice());
    }
    Ok(x)
}

/// Balance `(a, b)` in place preserving the tensor product $A \otimes B$ so $\|A\|_F \approx \|B\|_F$,
/// returning `Ok((na_before, nb_before))` (pre-balancing norms, or `Err` if non-finite).
///
/// Handles both moderate norm ratios (continuous `sqrt(nb / na)`) and extreme exponent gaps
/// such as `||A|| ~ 1e200, ||B|| ~ 1e-201` (exact power-of-two `half_diff` balancing with zero
/// mantissa rounding).
fn balance_sylvester_pair(a: &mut Mat<f64>, b: &mut Mat<f64>) -> Result<(f64, f64)> {
    // First guard against near-f64::MAX entries where `frobenius_norm` itself could overflow
    // before balancing by pre-balancing max magnitudes via exact integer binary exponents.
    let max_a = a
        .try_as_col_major_slice()
        .map_or(0.0, |s| s.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));
    let max_b = b
        .try_as_col_major_slice()
        .map_or(0.0, |s| s.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())));
    if !max_a.is_finite() || !max_b.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "Sylvester doubling pair became non-finite".to_owned(),
        });
    }
    if max_a > 0.0 && max_b > 0.0 {
        let ea = ilog2_floor_pos(max_a);
        let eb = ilog2_floor_pos(max_b);
        if (i64::from(ea) - i64::from(eb)).abs() > 200 {
            let half_diff = ((i64::from(eb) - i64::from(ea)) / 2) as i32;
            if let Some(flat_a) = a.try_as_col_major_slice_mut() {
                for v in flat_a.iter_mut() {
                    *v = scale_by_pow2_exp(*v, half_diff);
                }
            }
            if let Some(flat_b) = b.try_as_col_major_slice_mut() {
                for v in flat_b.iter_mut() {
                    *v = scale_by_pow2_exp(*v, -half_diff);
                }
            }
        }
    }

    let na = frobenius_norm(a.as_ref())?;
    let nb = frobenius_norm(b.as_ref())?;
    if na > 0.0 && nb > 0.0 {
        let ratio = nb / na;
        let used_continuous = if ratio.is_finite() && ratio > 0.0 {
            let scale = ratio.sqrt();
            let inv_scale = 1.0 / scale;
            if scale.is_finite() && inv_scale.is_finite() && scale > 0.0 && inv_scale > 0.0 {
                if let Some(flat_a) = a.try_as_col_major_slice_mut() {
                    for v in flat_a.iter_mut() {
                        *v *= scale;
                    }
                }
                if let Some(flat_b) = b.try_as_col_major_slice_mut() {
                    for v in flat_b.iter_mut() {
                        *v *= inv_scale;
                    }
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if !used_continuous {
            let half_diff =
                ((i64::from(ilog2_floor_pos(nb)) - i64::from(ilog2_floor_pos(na))) / 2) as i32;
            if let Some(flat_a) = a.try_as_col_major_slice_mut() {
                for v in flat_a.iter_mut() {
                    *v = scale_by_pow2_exp(*v, half_diff);
                }
            }
            if let Some(flat_b) = b.try_as_col_major_slice_mut() {
                for v in flat_b.iter_mut() {
                    *v = scale_by_pow2_exp(*v, -half_diff);
                }
            }
        }
    }
    Ok((na, nb))
}

/// Solve the discrete-time Sylvester equation $X - A X B = C$.
///
/// Uses norm-balanced Smith quadratic doubling whenever $\rho(A) \rho(B) < 1$. If doubling does
/// not converge (for example, when $\rho(A) \rho(B) \ge 1$ while $I_{mn} - B^\top \otimes A$
/// remains invertible) and $m n \le 512$, falls back to the exact Kronecker [`Lu`] solve.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for empty inputs, [`Error::DimensionMismatch`] for
/// incompatible shapes, [`Error::NonFiniteInput`] for non-finite entries,
/// [`Error::SingularMatrix`] if $I_{mn} - B^\top \otimes A$ is singular on Kronecker fallback,
/// [`Error::AllocationFailed`] on allocation failure, or [`Error::ConvergenceFailure`] if
/// doubling fails on a system larger than `m * n > 512`.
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
    validate_finite_mat_named("a", a)?;
    validate_finite_mat_named("b", b)?;
    validate_finite_mat_named("c", c)?;

    let dim_max = m.max(n);
    let par = auto_gemm_par(dim_max, dim_max, dim_max);
    let mut ws = Workspace::new();

    let mut a_cur = Mat::<f64>::try_zeros(m, m)?;
    a_cur.as_mut().copy_from(a)?;
    let mut b_cur = Mat::<f64>::try_zeros(n, n)?;
    b_cur.as_mut().copy_from(b)?;
    let mut a_next = Mat::<f64>::try_zeros(m, m)?;
    let mut b_next = Mat::<f64>::try_zeros(n, n)?;
    let mut x = Mat::<f64>::try_zeros(m, n)?;
    x.as_mut().copy_from(c)?;
    let mut tmp = Mat::<f64>::try_zeros(m, n)?;
    let mut delta = Mat::<f64>::try_zeros(m, n)?;

    // Balance initial `(a_cur, b_cur)` BEFORE `iter = 0` so extreme complementary norms
    // (e.g. `||A|| = 1e200`, `||B|| = 1e-201`) never overflow on the very first squaring step.
    if balance_sylvester_pair(&mut a_cur, &mut b_cur).is_ok() {
        for _iter in 0..MAX_DOUBLING_ITER {
            gemm_into(
                0.0,
                tmp.as_mut(),
                1.0,
                a_cur.as_ref(),
                x.as_ref(),
                par,
                &mut ws,
            )?;
            gemm_into(
                0.0,
                delta.as_mut(),
                1.0,
                tmp.as_ref(),
                b_cur.as_ref(),
                par,
                &mut ws,
            )?;
            if let (Some(xs), Some(ds)) = (
                x.try_as_col_major_slice_mut(),
                delta.try_as_col_major_slice(),
            ) {
                for (xv, &dv) in xs.iter_mut().zip(ds.iter()) {
                    *xv += dv;
                }
            }
            gemm_into(
                0.0,
                a_next.as_mut(),
                1.0,
                a_cur.as_ref(),
                a_cur.as_ref(),
                par,
                &mut ws,
            )?;
            gemm_into(
                0.0,
                b_next.as_mut(),
                1.0,
                b_cur.as_ref(),
                b_cur.as_ref(),
                par,
                &mut ws,
            )?;

            let (Ok(x_norm), Ok(delta_norm), Ok((na, nb))) = (
                frobenius_norm(x.as_ref()),
                frobenius_norm(delta.as_ref()),
                balance_sylvester_pair(&mut a_next, &mut b_next),
            ) else {
                break;
            };

            let prod_norm = na.sqrt() * nb.sqrt();
            core::mem::swap(&mut a_cur, &mut a_next);
            core::mem::swap(&mut b_cur, &mut b_next);

            let delta_ok = if x_norm > 0.0 {
                delta_norm <= 1e-14 * x_norm
            } else {
                delta_norm == 0.0
            };
            if delta_ok && prod_norm <= 1e-13 {
                return Ok(x);
            }
        }
    }

    if m.saturating_mul(n) <= MAX_KRON_FALLBACK_DIM {
        return solve_discrete_sylvester_kronecker(a, b, c);
    }

    Err(Error::ConvergenceFailure {
        algorithm: "discrete Sylvester (Smith doubling)".to_owned(),
        iterations: MAX_DOUBLING_ITER,
        detail: "doubling did not converge and system exceeds Kronecker fallback limit (m*n > 512)"
            .to_owned(),
    })
}

/// Compute $(A + U C V)^{-1}$ via the Sherman–Morrison–Woodbury identity:
///
/// $$(A + U C V)^{-1} = A^{-1} - A^{-1} U \bigl(C^{-1} + V A^{-1} U\bigr)^{-1} V A^{-1}.$$
///
/// # Arguments
///
/// - `a_inv`: $n \times n$ matrix $A^{-1}$
/// - `u`: $n \times k$ matrix $U$
/// - `c_inv`: $k \times k$ matrix $C^{-1}$
/// - `v`: $k \times n$ matrix $V$
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for empty inputs, [`Error::DimensionMismatch`] for
/// incompatible shapes, [`Error::NonFiniteInput`] for non-finite entries,
/// [`Error::SingularMatrix`] if the capacitance matrix $C^{-1} + V A^{-1} U$ is singular, or
/// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow.
pub fn woodbury_update(
    a_inv: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    c_inv: MatRef<'_, f64>,
    v: MatRef<'_, f64>,
) -> Result<Mat<f64>> {
    let n = validate_non_empty_square_mat("woodbury_update a_inv", a_inv)?;
    let k = validate_non_empty_square_mat("woodbury_update c_inv", c_inv)?;
    if u.nrows() != n {
        return Err(Error::DimensionMismatch {
            context: "woodbury_update u rows".to_owned(),
            expected: n,
            actual: u.nrows(),
        });
    }
    if u.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "woodbury_update u cols".to_owned(),
            expected: k,
            actual: u.ncols(),
        });
    }
    if v.nrows() != k {
        return Err(Error::DimensionMismatch {
            context: "woodbury_update v rows".to_owned(),
            expected: k,
            actual: v.nrows(),
        });
    }
    if v.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "woodbury_update v cols".to_owned(),
            expected: n,
            actual: v.ncols(),
        });
    }

    validate_finite_mat_named("a_inv", a_inv)?;
    validate_finite_mat_named("u", u)?;
    validate_finite_mat_named("c_inv", c_inv)?;
    validate_finite_mat_named("v", v)?;

    let par = auto_gemm_par(n, n, k);
    let mut ws = Workspace::new();

    let mut a_inv_u = Mat::<f64>::try_zeros(n, k)?;
    gemm_into(0.0, a_inv_u.as_mut(), 1.0, a_inv, u, par, &mut ws)?;

    let mut v_a_inv = Mat::<f64>::try_zeros(k, n)?;
    gemm_into(0.0, v_a_inv.as_mut(), 1.0, v, a_inv, par, &mut ws)?;

    let mut cap = Mat::<f64>::try_zeros(k, k)?;
    cap.as_mut().copy_from(c_inv)?;
    gemm_into(1.0, cap.as_mut(), 1.0, v, a_inv_u.as_ref(), par, &mut ws)?;

    let lu = Lu::factor(cap.as_ref())?;
    let mut solved = Mat::<f64>::try_zeros(k, n)?;
    lu.solve_mat_into(v_a_inv.as_ref(), solved.as_mut(), par, &mut ws)?;

    let mut out = Mat::<f64>::try_zeros(n, n)?;
    out.as_mut().copy_from(a_inv)?;
    gemm_into(
        1.0,
        out.as_mut(),
        -1.0,
        a_inv_u.as_ref(),
        solved.as_ref(),
        par,
        &mut ws,
    )?;

    validate_finite_mat_named("out", out.as_ref()).map_err(|_| Error::NumericalInstability {
        detail: "woodbury_update produced non-finite values".to_owned(),
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, Par, Workspace, frobenius_norm};

    use super::{
        khatri_rao, khatri_rao_into, kronecker, kronecker_into, solve_discrete_lyapunov,
        solve_discrete_lyapunov_into, solve_discrete_sylvester, woodbury_update,
    };
    use crate::lu::Lu;

    #[test]
    fn kronecker_and_khatri_rao_match_exact_definitions_across_layouts() {
        let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let b = Mat::from_row_major_slice(&[0.0, 5.0, 6.0, 7.0], 2, 2).unwrap();

        let kron = kronecker(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(kron.shape(), (4, 4));
        assert_eq!(kron[(0, 1)], 5.0);
        assert_eq!(kron[(1, 3)], 14.0);
        assert_eq!(kron[(3, 3)], 28.0);

        let mut kron_rm = Mat::<f64>::zeros_row_major(4, 4);
        kronecker_into(a.as_ref(), b.as_ref(), kron_rm.as_mut()).unwrap();
        assert_eq!(kron.as_ref(), kron_rm.as_ref());

        let kr = khatri_rao(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(kr.shape(), (4, 2));
        assert_eq!(kr[(0, 0)], 0.0);
        assert_eq!(kr[(1, 0)], 6.0);
        assert_eq!(kr[(2, 0)], 0.0);
        assert_eq!(kr[(3, 0)], 18.0);
        assert_eq!(kr[(0, 1)], 10.0);
        assert_eq!(kr[(3, 1)], 28.0);

        let mut kr_into = Mat::<f64>::zeros_row_major(4, 2);
        khatri_rao_into(a.as_ref(), b.as_ref(), kr_into.as_mut()).unwrap();
        assert_eq!(kr.as_ref(), kr_into.as_ref());
    }

    #[test]
    fn discrete_lyapunov_residual_bitwise_symmetry_and_unstable_rejection() {
        let a = Mat::from_row_major_slice(
            &[
                0.7, 0.2, -0.1, //
                -0.15, 0.6, 0.2, //
                0.05, -0.1, 0.75,
            ],
            3,
            3,
        )
        .unwrap();
        let q = Mat::from_row_major_slice(
            &[
                2.0, 0.4, -0.2, //
                0.4, 1.5, 0.3, //
                -0.2, 0.3, 1.0,
            ],
            3,
            3,
        )
        .unwrap();

        let x = solve_discrete_lyapunov(a.as_ref(), q.as_ref()).unwrap();
        let ax = gemm(a.as_ref(), x.as_ref(), Par::Seq).unwrap();
        let axat = gemm(ax.as_ref(), a.as_ref().transpose(), Par::Seq).unwrap();
        let res = Mat::from_fn(3, 3, |i, j| x[(i, j)] - axat[(i, j)] - q[(i, j)]);
        assert!(frobenius_norm(res.as_ref()).unwrap() <= 1e-12);

        // Exact bitwise symmetry for symmetric Q.
        for j in 0..3 {
            for i in 0..3 {
                assert_eq!(x[(i, j)].to_bits(), x[(j, i)].to_bits());
            }
        }

        // Verify `_into` matches and preserves bitwise symmetry.
        let mut x_into = Mat::<f64>::zeros_row_major(3, 3);
        let mut ws = Workspace::new();
        solve_discrete_lyapunov_into(a.as_ref(), q.as_ref(), x_into.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        for j in 0..3 {
            for i in 0..3 {
                assert_eq!(x_into[(i, j)].to_bits(), x_into[(j, i)].to_bits());
                assert!((x_into[(i, j)] - x[(i, j)]).abs() <= 1e-13);
            }
        }

        // Unstable spectral radius >= 1 must fail closed without clobbering `out`.
        let unstable = Mat::from_row_major_slice(&[1.2, 0.0, 0.0, 0.5], 2, 2).unwrap();
        let eye2 = Mat::<f64>::identity(2, 2);
        let mut sentinel = Mat::from_fn(2, 2, |_, _| 42.0);
        assert!(matches!(
            solve_discrete_lyapunov_into(
                unstable.as_ref(),
                eye2.as_ref(),
                sentinel.as_mut(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::ConvergenceFailure { .. })
        ));
        assert_eq!(sentinel[(0, 0)], 42.0);

        // Large n = 68 >= LYAPUNOV_BLAS3_THRESHOLD exercises the BLAS-3 gemm_into doubling path.
        let n_big = 68;
        let a_big = Mat::from_fn(n_big, n_big, |i, j| {
            if i == j {
                0.55
            } else if i + 1 == j {
                0.15
            } else if j + 1 == i {
                -0.1
            } else {
                0.0
            }
        });
        let q_big = Mat::from_fn(n_big, n_big, |i, j| {
            if i == j {
                2.0
            } else if i.abs_diff(j) == 1 {
                0.25
            } else {
                0.0
            }
        });
        let x_big = solve_discrete_lyapunov(a_big.as_ref(), q_big.as_ref()).unwrap();
        for j in 0..n_big {
            for i in 0..n_big {
                assert_eq!(x_big[(i, j)].to_bits(), x_big[(j, i)].to_bits());
            }
        }
        let axb = gemm(a_big.as_ref(), x_big.as_ref(), Par::Seq).unwrap();
        let axbat = gemm(axb.as_ref(), a_big.as_ref().transpose(), Par::Seq).unwrap();
        let res_big = Mat::from_fn(n_big, n_big, |i, j| {
            x_big[(i, j)] - axbat[(i, j)] - q_big[(i, j)]
        });
        assert!(
            frobenius_norm(res_big.as_ref()).unwrap()
                <= 1e-12 * frobenius_norm(x_big.as_ref()).unwrap()
        );
    }

    #[test]
    fn discrete_sylvester_handles_contractive_unbalanced_and_kronecker_fallback() {
        let a = Mat::from_row_major_slice(&[0.5, 0.2, -0.1, 0.4], 2, 2).unwrap();
        let b = Mat::from_row_major_slice(&[0.6, -0.2, 0.1, 0.3, 0.0, 0.1, -0.1, 0.2, 0.5], 3, 3)
            .unwrap();
        let c = Mat::from_row_major_slice(&[1.0, -2.0, 3.0, 0.5, 1.5, -1.0], 2, 3).unwrap();

        let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()).unwrap();
        let ax = gemm(a.as_ref(), x.as_ref(), Par::Seq).unwrap();
        let axb = gemm(ax.as_ref(), b.as_ref(), Par::Seq).unwrap();
        let res = Mat::from_fn(2, 3, |i, j| x[(i, j)] - axb[(i, j)] - c[(i, j)]);
        assert!(frobenius_norm(res.as_ref()).unwrap() <= 1e-12);

        // Unbalanced norms (||A|| > 1, ||B|| << 1, rho(A)*rho(B) < 1).
        let a_big = Mat::from_row_major_slice(&[4.0, 1.0, 0.0, 3.0], 2, 2).unwrap();
        let b_small = Mat::from_row_major_slice(&[0.1, 0.02, -0.01, 0.08], 2, 2).unwrap();
        let c2 = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let x2 = solve_discrete_sylvester(a_big.as_ref(), b_small.as_ref(), c2.as_ref()).unwrap();
        let ax2 = gemm(a_big.as_ref(), x2.as_ref(), Par::Seq).unwrap();
        let axb2 = gemm(ax2.as_ref(), b_small.as_ref(), Par::Seq).unwrap();
        let res2 = Mat::from_fn(2, 2, |i, j| x2[(i, j)] - axb2[(i, j)] - c2[(i, j)]);
        assert!(frobenius_norm(res2.as_ref()).unwrap() <= 1e-12);

        // Non-contractive fallback (rho(A)*rho(B) > 1, I - B^T kron A invertible).
        let a_exp = Mat::from_row_major_slice(&[2.0, 0.1, 0.0, 1.5], 2, 2).unwrap();
        let b_exp = Mat::from_row_major_slice(&[1.2, 0.0, 0.2, 1.3], 2, 2).unwrap();
        let x3 = solve_discrete_sylvester(a_exp.as_ref(), b_exp.as_ref(), c2.as_ref()).unwrap();
        let ax3 = gemm(a_exp.as_ref(), x3.as_ref(), Par::Seq).unwrap();
        let axb3 = gemm(ax3.as_ref(), b_exp.as_ref(), Par::Seq).unwrap();
        let res3 = Mat::from_fn(2, 2, |i, j| x3[(i, j)] - axb3[(i, j)] - c2[(i, j)]);
        assert!(frobenius_norm(res3.as_ref()).unwrap() <= 1e-12);

        // Singular Sylvester operator (lambda_A * lambda_B == 1) fails closed with SingularMatrix.
        let id2 = Mat::<f64>::identity(2, 2);
        assert!(matches!(
            solve_discrete_sylvester(id2.as_ref(), id2.as_ref(), c2.as_ref()),
            Err(Error::SingularMatrix { .. })
        ));

        // Extreme complementary norms above Kronecker fallback limit (24 * 24 = 576 > 512):
        // A = 1e200 * I_24, B = 1e-201 * I_24, C = I_24 => exact X = (10/9) * I_24.
        let n_ext = 24;
        let a_ext = Mat::from_fn(n_ext, n_ext, |i, j| if i == j { 1e200 } else { 0.0 });
        let b_ext = Mat::from_fn(n_ext, n_ext, |i, j| if i == j { 1e-201 } else { 0.0 });
        let c_ext = Mat::<f64>::identity(n_ext, n_ext);
        let x_ext =
            solve_discrete_sylvester(a_ext.as_ref(), b_ext.as_ref(), c_ext.as_ref()).unwrap();
        let expected = 10.0 / 9.0;
        for j in 0..n_ext {
            for i in 0..n_ext {
                let target = if i == j { expected } else { 0.0 };
                assert!(
                    (x_ext[(i, j)] - target).abs() <= 1e-13,
                    "ext Sylvester mismatch at ({i}, {j}): {} vs {target}",
                    x_ext[(i, j)]
                );
            }
        }
    }

    #[test]
    fn woodbury_update_matches_direct_inversion_to_1e_12() {
        let a = Mat::from_row_major_slice(
            &[
                5.0, 1.0, 0.0, 0.5, //
                1.0, 4.0, -0.5, 0.0, //
                0.0, -0.5, 3.0, 1.0, //
                0.5, 0.0, 1.0, 6.0,
            ],
            4,
            4,
        )
        .unwrap();
        let u =
            Mat::from_row_major_slice(&[1.0, 0.0, 0.5, -1.0, 0.2, 0.8, -0.3, 0.4], 4, 2).unwrap();
        let c = Mat::from_row_major_slice(&[2.0, 0.5, 0.5, 1.5], 2, 2).unwrap();
        let v =
            Mat::from_row_major_slice(&[0.3, -0.2, 1.0, 0.4, -0.5, 0.7, 0.1, 0.9], 2, 4).unwrap();

        let a_inv = Lu::factor(a.as_ref()).unwrap().inverse().unwrap();
        let c_inv = Lu::factor(c.as_ref()).unwrap().inverse().unwrap();

        let updated =
            woodbury_update(a_inv.as_ref(), u.as_ref(), c_inv.as_ref(), v.as_ref()).unwrap();

        let uc = gemm(u.as_ref(), c.as_ref(), Par::Seq).unwrap();
        let ucv = gemm(uc.as_ref(), v.as_ref(), Par::Seq).unwrap();
        let direct = Mat::from_fn(4, 4, |i, j| a[(i, j)] + ucv[(i, j)]);
        let direct_inv = Lu::factor(direct.as_ref()).unwrap().inverse().unwrap();

        let diff = Mat::from_fn(4, 4, |i, j| updated[(i, j)] - direct_inv[(i, j)]);
        assert!(frobenius_norm(diff.as_ref()).unwrap() <= 1e-12);
    }
}
