//! Matrix products (Kronecker, Khatri–Rao), discrete-time Lyapunov and Sylvester equation
//! solvers, and Sherman–Morrison–Woodbury low-rank inverse updates.
//!
//! - [`solve_discrete_lyapunov_into`] runs Smith's quadratically convergent doubling algorithm
//!   inside a caller-supplied [`Workspace`] with strictly `0` heap allocations after warm-up,
//!   bitwise-symmetrizes solutions for symmetric $Q$, and fails closed with
//!   [`Error::ConvergenceFailure`] whenever $\rho(A) \ge 1$.
//! - [`solve_discrete_sylvester`] combines norm-balanced Smith doubling with a direct Kronecker
//!   [`Lu`] fallback for general invertible systems with $m n \le 512$.
//! - [`woodbury_update`] evaluates $(A + U C V)^{-1}$ via BLAS-3 [`linearspan_blas::gemm_into`]
//!   and equilibrated LU of the $k \times k$ capacitance matrix.

use linearspan_blas::{
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    gemm_into, symmetrize_in_place,
};
use linearspan_core::{
    Col, Error, Execution, Mat, MatMut, MatRef, Result, Workspace, auto_gemm_par,
    exact::{scaled_quadruple_sum, scaled_triple_sum},
    frobenius_norm, validate_finite_mat_named,
};

use crate::lu::Lu;
use crate::{ilog2_floor_pos, scale_by_pow2_exp, validate_non_empty_square_mat};

const MAX_DOUBLING_ITER: usize = 100;
const MAX_KRON_FALLBACK_DIM: usize = 512;

// Every pair in a Kronecker block occurs in the output. Monotonic
// rounding lets two endpoint products detect overflow and underflow
// before the first write. Khatri–Rao pairs only matching columns.
fn check_outer_range(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<()> {
    fn bounds(x: MatRef<'_, f64>) -> (f64, f64) {
        let (mut low, mut high) = (f64::MAX, 0.0_f64);
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                let v = x[(i, j)].abs();
                if v != 0. {
                    low = low.min(v);
                    high = high.max(v);
                }
            }
        }
        (low, high)
    }
    let (amin, amax) = bounds(a);
    let (bmin, bmax) = bounds(b);
    if amax != 0. && bmax != 0. && (!(amax * bmax).is_finite() || amin * bmin == 0.) {
        return Err(Error::NumericalInstability {
            detail: "outer product outside the binary64 range".to_owned(),
        });
    }
    Ok(())
}

/// Compute the Kronecker product $A \otimes B$ into `out` with strictly `0` heap allocations.
///
/// For $A \in \mathbb{R}^{m_1 \times n_1}$ and $B \in \mathbb{R}^{m_2 \times n_2}$, writes the
/// $(m_1 m_2) \times (n_1 n_2)$ block matrix with $(i_1, j_1)$-th block $A_{i_1, j_1} B$.
///
/// # Errors
///
/// Returns [`Error::NumericalInstability`] if a product overflows or a
/// nonzero product rounds to zero. Validation precedes output writes.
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

    check_outer_range(a, b)?;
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
/// Returns [`Error::NumericalInstability`] if a product overflows or a
/// nonzero product rounds to zero. Validation precedes output writes.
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
/// Returns [`Error::NumericalInstability`] if a product overflows or a
/// nonzero product rounds to zero. Validation precedes output writes.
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
        check_outer_range(a.col(j)?, b.col(j)?)?;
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
/// Returns [`Error::NumericalInstability`] if a product overflows or a
/// nonzero product rounds to zero. Validation precedes output writes.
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
    // Keep the test relative even when the data are subnormal. Forming
    // 1e-13 * scale first could round away the comparison threshold.
    let scale = frobenius_norm(m)?;
    if scale == 0.0 {
        return Ok(true);
    }
    for j in 0..n {
        for i in (j + 1)..n {
            if (m[(i, j)] - m[(j, i)]).abs() / scale > 1e-13 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn diagonal(a: MatRef<'_, f64>) -> bool {
    (0..a.ncols()).all(|j| (0..a.nrows()).all(|i| i == j || a[(i, j)] == 0.0))
}

fn scaled_quotient((a, ea): (f64, i32), (b, eb): (f64, i32)) -> Result<f64> {
    let x = scale_by_pow2_exp(a / b, ea - eb);
    if !x.is_finite() || (x == 0.0 && a != 0.0) {
        return Err(Error::NumericalInstability {
            detail: "matrix equation quotient outside the binary64 range".to_owned(),
        });
    }
    Ok(x)
}

// For diagonal factors each equation is independent. One fused subtraction
// keeps e.g. 1 - (1+2^-40)(1-2^-40) = 2^-80, even though a*b rounds to 1.
// An overflowing denominator can still yield a finite, nonzero solution.
fn diagonal_sylvester(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
) -> Result<()> {
    for j in 0..b.nrows() {
        for i in 0..a.nrows() {
            let (ai, bj, c) = (a[(i, i)], b[(j, j)], rhs[(i, j)]);
            let d = (-ai).mul_add(bj, 1.0);
            if d == 0.0 {
                return Err(Error::SingularMatrix {
                    detail: format!("Sylvester diagonal product equals one at ({i}, {j})"),
                });
            }
            out[(i, j)] = if d.is_finite() {
                scaled_quotient((c, 0), (d, 0))?
            } else {
                let e = ilog2_floor_pos(c.abs());
                scaled_quotient(
                    (scale_by_pow2_exp(c, -e), e),
                    scaled_triple_sum([[1., 1., 1.], [-ai, bj, 1.]])?,
                )?
            };
        }
    }
    Ok(())
}

// Smith doubling repeatedly squares decaying powers. A working entry
// can legitimately round to zero long before the other modes converge.
// Below 2^-480 an input pair may have bits below 2^-1064. Keep the
// exponent separate for those iterations. The buffers here are compact,
// finite temporaries. A failed range check ends doubling in either solver.
fn smith_product(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    run: impl FnOnce(MatMut<'_, f64>) -> Result<()>,
) -> Result<bool> {
    let tiny = |m: MatRef<'_, f64>| {
        m.as_storage_slice()
            .iter()
            .any(|v| *v != 0. && v.abs() < f64::from_bits((1023 - 480) << 52))
    };
    if tiny(a) || tiny(b) {
        for j in 0..out.ncols() {
            for i in 0..out.nrows() {
                let terms = (0..a.ncols()).map(|k| [a[(i, k)], b[(k, j)], 1.]);
                let (m, e) = scaled_triple_sum(terms.clone())?;
                if e > 1023 {
                    return Ok(false);
                }
                // A subnormal rounding can require more than 53 bits.
                // Only an exact magnitude <= half a unit vanishes.
                out[(i, j)] = if e == -1075 {
                    // A mantissa rounded to 1 can hide a positive tail
                    // above the halfway point. Compare to it exactly.
                    let unit = f64::from_bits(1).copysign(m);
                    let above = m.abs() > 1. || {
                        let (tail, _) = scaled_triple_sum(terms.chain([[-unit, 0.5, 1.]]))?;
                        tail != 0. && tail.is_sign_positive() == m.is_sign_positive()
                    };
                    if above { unit } else { 0.0_f64.copysign(m) }
                } else if (-1074..-1022).contains(&e) {
                    linearspan_core::exact::sum_triple_products(terms)?
                } else {
                    scale_by_pow2_exp(m, e)
                };
            }
        }
        return Ok(true);
    }
    match run(out) {
        Ok(()) => Ok(true),
        Err(Error::NumericalInstability { .. } | Error::NonFiniteInput { .. }) => Ok(false),
        Err(other) => Err(other),
    }
}

fn validate_lyapunov_shape(a: MatRef<'_, f64>, q: MatRef<'_, f64>) -> Result<usize> {
    let n = validate_non_empty_square_mat("solve_discrete_lyapunov A", a)?;
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "solve_discrete_lyapunov Q shape".to_owned(),
            expected: n,
            actual: if q.nrows() != n { q.nrows() } else { q.ncols() },
        });
    }
    Ok(n)
}

/// Solve the discrete-time Lyapunov equation $X = A X A^\top + Q$ into `out` via Smith's
/// quadratically convergent doubling algorithm using a reusable [`Workspace`] (`0` heap
/// allocations after warm-up).
///
/// - For diagonal `a`, solves each scalar equation with a fused denominator.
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
pub fn solve_discrete_lyapunov_into<'exec>(
    a: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let par = par.into();
    let n = validate_lyapunov_shape(a, q)?;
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
    if diagonal(a) {
        if (0..n).any(|i| a[(i, i)].abs() >= 1.0) {
            return Err(Error::ConvergenceFailure {
                algorithm: "discrete Lyapunov".to_owned(),
                iterations: 0,
                detail: "diagonal A is not Schur-stable".to_owned(),
            });
        }
        // Stage the result so an unrepresentable quotient never changes out.
        let frame = ws.try_scope(mat_bytes)?;
        let (buf, _) = frame.try_alloc::<f64>(nn)?;
        let mut x = MatMut::from_col_major_slice_mut(buf, n, n)?;
        diagonal_sylvester(a, a, q, x.reborrow_mut())?;
        if q_sym {
            symmetrize_in_place(x.reborrow_mut())?;
        }
        out.copy_from(x.as_ref())?;
        return Ok(());
    }
    let scratch_bytes = gemm_workspace_bytes(n, n, n, par)?;
    let total_bytes = mat_bytes
        .checked_mul(5)
        .and_then(|bytes| bytes.checked_add(scratch_bytes))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;

    // Keep both powers, the partial sum and the two products disjoint.
    // The three GEMMs run in sequence and share the remaining frame.
    let frame = ws.try_scope(total_bytes)?;
    let (a_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (next_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (x_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (tmp_buf, frame) = frame.try_alloc::<f64>(nn)?;
    let (delta_buf, mut scratch) = frame.try_alloc::<f64>(nn)?;
    let mut a_cur = MatMut::from_col_major_slice_mut(a_buf, n, n)?;
    let mut a_next = MatMut::from_col_major_slice_mut(next_buf, n, n)?;
    let mut tmp = MatMut::from_col_major_slice_mut(tmp_buf, n, n)?;
    a_cur.copy_from(a)?;
    MatMut::from_col_major_slice_mut(x_buf, n, n)?.copy_from(q)?;

    for iter in 0..MAX_DOUBLING_ITER {
        let diverged = || Error::ConvergenceFailure {
            algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
            iterations: iter + 1,
            detail: "a matrix or its norm overflowed during doubling".to_owned(),
        };
        let mut multiply = |dst: MatMut<'_, f64>, left: MatRef<'_, f64>, right: MatRef<'_, f64>| {
            if smith_product(left, right, dst, |out| {
                gemm_into_with_frame(0., out, 1., left, right, par, scratch.reborrow())
            })? {
                Ok(())
            } else {
                Err(diverged())
            }
        };
        let power = a_cur.as_ref();
        multiply(
            tmp.reborrow_mut(),
            power,
            MatRef::from_col_major_slice(x_buf, n, n)?,
        )?;
        multiply(
            MatMut::from_col_major_slice_mut(delta_buf, n, n)?,
            tmp.as_ref(),
            power.transpose(),
        )?;
        let mut finite = true;
        for (xv, &dv) in x_buf.iter_mut().zip(delta_buf.iter()) {
            *xv += dv;
            finite &= xv.is_finite();
        }
        multiply(a_next.reborrow_mut(), power, power)?;

        if !finite {
            return Err(diverged());
        }
        let a_norm = frobenius_norm(a_next.as_ref()).map_err(|_| diverged())?;
        core::mem::swap(&mut a_cur, &mut a_next);

        // Neither norm of the partial sum can certify convergence while
        // the matrix power is large. Avoid two full traversals in that case.
        if a_norm > 1e-13 {
            continue;
        }
        let x_norm =
            frobenius_norm(MatRef::from_col_major_slice(x_buf, n, n)?).map_err(|_| diverged())?;
        let delta_norm = frobenius_norm(MatRef::from_col_major_slice(delta_buf, n, n)?)
            .map_err(|_| diverged())?;
        if delta_norm == 0.0 || (x_norm > 0.0 && delta_norm / x_norm <= 1e-14) {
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
/// Uses the same Smith doubling algorithm as [`solve_discrete_lyapunov_into`].
/// Guarantees exact bitwise symmetry whenever `q` is symmetric.
///
/// # Errors
///
/// Propagates the shape, numerical, allocation and convergence errors of
/// [`solve_discrete_lyapunov_into`].
pub fn solve_discrete_lyapunov(a: MatRef<'_, f64>, q: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let n = validate_lyapunov_shape(a, q)?;
    let mut out = Mat::<f64>::try_zeros(n, n)?;
    let mut ws = Workspace::new();
    solve_discrete_lyapunov_into(a, q, out.as_mut(), auto_gemm_par(n, n, n), &mut ws)?;
    Ok(out)
}

/// Direct Kronecker linear-system fallback for $X - A X B = C$:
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
        let (row, col) = (i % m, i / m);
        sys[(i, i)] = (-a[(row, row)]).mul_add(b[(col, col)], 1.0);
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

/// Balance maximum exponents before squaring. Multiplying by unrelated
/// rounded factors can move a product across one and change convergence.
fn balance_sylvester_pair(a: &mut Mat<f64>, b: &mut Mat<f64>) -> Result<(f64, f64)> {
    let peak = |m: &Mat<f64>| {
        m.as_ref()
            .as_storage_slice()
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
    };
    let (ma, mb) = (peak(a), peak(b));
    if ma > 0.0 && mb > 0.0 {
        let shift = (ilog2_floor_pos(mb) - ilog2_floor_pos(ma)) / 2;
        if shift != 0 {
            for (m, exp) in [(a.as_mut(), shift), (b.as_mut(), -shift)] {
                let mut m = m;
                for j in 0..m.ncols() {
                    for i in 0..m.nrows() {
                        let old = m[(i, j)];
                        let value = scale_by_pow2_exp(old, exp);
                        if !value.is_finite()
                            || (value.abs() < f64::MIN_POSITIVE
                                && scale_by_pow2_exp(value, -exp) != old)
                        {
                            return Err(Error::NumericalInstability {
                                detail: "Sylvester balancing would lose input bits".to_owned(),
                            });
                        }
                        m[(i, j)] = value;
                    }
                }
            }
        }
    }
    Ok((frobenius_norm(a.as_ref())?, frobenius_norm(b.as_ref())?))
}

/// Solve the discrete-time Sylvester equation $X - A X B = C$.
///
/// For diagonal inputs, evaluates each denominator with a fused multiply-add.
/// Otherwise uses power-of-two balanced Smith quadratic doubling whenever $\rho(A) \rho(B) < 1$. If doubling does
/// not converge (for example, when $\rho(A) \rho(B) \ge 1$ while $I_{mn} - B^\top \otimes A$
/// remains invertible) and $m n \le 512$, falls back to the direct Kronecker [`Lu`] solve.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for empty inputs, [`Error::DimensionMismatch`] for
/// incompatible shapes, [`Error::NonFiniteInput`] for non-finite entries,
/// [`Error::SingularMatrix`] if $I_{mn} - B^\top \otimes A$ is singular on Kronecker fallback,
/// [`Error::NumericalInstability`] for an unrepresentable diagonal solution,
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

    if diagonal(a) && diagonal(b) {
        let mut x = Mat::<f64>::try_zeros(m, n)?;
        diagonal_sylvester(a, b, c, x.as_mut())?;
        return Ok(x);
    }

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
    let mut iterations = 0;
    if balance_sylvester_pair(&mut a_cur, &mut b_cur).is_ok() {
        for _ in 0..MAX_DOUBLING_ITER {
            iterations += 1;
            let mut multiply =
                |dst: MatMut<'_, f64>, left: MatRef<'_, f64>, right: MatRef<'_, f64>| {
                    smith_product(left, right, dst, |out| {
                        gemm_into(0., out, 1., left, right, par, &mut ws)
                    })
                };
            // Overflow in any temporary can coexist with an invertible
            // original system. Let the Kronecker fallback decide.
            if !multiply(tmp.as_mut(), a_cur.as_ref(), x.as_ref())?
                || !multiply(delta.as_mut(), tmp.as_ref(), b_cur.as_ref())?
            {
                break;
            }
            if let (Some(xs), Some(ds)) = (
                x.try_as_col_major_slice_mut(),
                delta.try_as_col_major_slice(),
            ) {
                for (xv, &dv) in xs.iter_mut().zip(ds.iter()) {
                    *xv += dv;
                }
            }
            if !multiply(a_next.as_mut(), a_cur.as_ref(), a_cur.as_ref())?
                || !multiply(b_next.as_mut(), b_cur.as_ref(), b_cur.as_ref())?
            {
                break;
            }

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
                delta_norm / x_norm <= 1e-14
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
        iterations,
        detail: "doubling did not converge and system exceeds Kronecker fallback limit (m*n > 512)"
            .to_owned(),
    })
}

mod woodbury;
#[cfg(test)]
mod woodbury_tests;

// Rank one has a scalar capacitance. Keeping its binary exponent separate
// avoids both overflow in vBu and underflow in a subsequent division.
fn rank_one_update(
    b: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    d: f64,
    v: MatRef<'_, f64>,
) -> Result<Mat<f64>> {
    let n = b.nrows();
    let den = scaled_triple_sum(
        core::iter::once([d, 1.0, 1.0])
            .chain((0..n).flat_map(|r| (0..n).map(move |s| [v[(0, r)], b[(r, s)], u[(s, 0)]]))),
    )?;
    if den.0 == 0.0 {
        return Err(Error::SingularMatrix {
            detail: "zero rank-one Woodbury capacitance".to_owned(),
        });
    }

    let mut out = Mat::<f64>::try_zeros(n, n)?;
    let mut z = Vec::new();
    z.try_reserve_exact(n)
        .map_err(|_| Error::AllocationFailed {
            bytes: n.saturating_mul(size_of::<(f64, i32)>()),
            align: align_of::<(f64, i32)>(),
        })?;
    for i in 0..n {
        z.push(scaled_triple_sum(
            (0..n).map(|s| [b[(i, s)], u[(s, 0)], 1.0]),
        )?);
    }
    for j in 0..n {
        let (h, eh) = scaled_triple_sum((0..n).map(|r| [v[(0, r)], b[(r, j)], 1.0]))?;
        for i in 0..n {
            let bij = b[(i, j)];
            let (g, eg) = z[i];
            if g == 0.0 || h == 0.0 {
                out[(i, j)] = bij;
                continue;
            }
            let corr = scale_by_pow2_exp(g * h / den.0, eg + eh - den.1);
            let candidate = bij - corr;
            if candidate.is_finite()
                && candidate != 0.0
                && candidate.abs() >= bij.abs().max(corr.abs()) / 1024.0
            {
                out[(i, j)] = candidate;
                continue;
            }
            // More than ten bits could be lost to subtraction. Evaluate the
            // bordered determinant before dividing. In the expansion of
            // B_ij * (d + vBu) - (Bu)_i * (vB)_j, the entire row r == i
            // and column s == j cancel identically.
            let terms = (0..n)
                .filter(|&r| r != i && v[(0, r)] != 0.0)
                .flat_map(|r| {
                    (0..n)
                        .filter(|&s| s != j && u[(s, 0)] != 0.0)
                        .flat_map(move |s| {
                            [
                                [bij, v[(0, r)], b[(r, s)], u[(s, 0)]],
                                [-b[(i, s)], v[(0, r)], b[(r, j)], u[(s, 0)]],
                            ]
                        })
                });
            let numerator = scaled_quadruple_sum(core::iter::once([bij, d, 1., 1.]).chain(terms))?;
            out[(i, j)] = scaled_quotient(numerator, den)?;
        }
    }
    Ok(out)
}

/// Compute $(A + U C V)^{-1}$ via the Sherman–Morrison–Woodbury identity:
///
/// $$(A + U C V)^{-1} = A^{-1} - A^{-1} U \bigl(C^{-1} + V A^{-1} U\bigr)^{-1} V A^{-1}.$$
///
/// For rank one the scalar capacitance is accumulated exactly and scaled
/// before rounding. Near cancellation the affected entry is recomputed as
/// a ratio of determinants. This costs an extra $O(n^2)$ per such entry.
///
/// For multiple columns we equilibrate the capacitance system. If subtraction
/// cancels whole rows or columns, we recover them from independent update
/// constraints using equilibrated LU. Pivoted QR selects the equations
/// when there are more constraints than unknowns. Isolated entries can
/// still lose relative accuracy. Rechecking a cancelled capacitance entry
/// by exact accumulation costs an additional $O(n^2)$ per entry.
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

    if k == 1 {
        return rank_one_update(a_inv, u, c_inv[(0, 0)], v);
    }

    woodbury::update(a_inv, u, c_inv, v).map_err(|error| match error {
        // All inputs were checked above. A non-finite value here is
        // an intermediate arithmetic failure.
        Error::NonFiniteInput { .. } => Error::NumericalInstability {
            detail: "non-finite intermediate in Woodbury update".to_owned(),
        },
        other => other,
    })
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
    fn smith_powers_keep_the_bit_above_a_subnormal_midpoint() {
        let u = f64::from_bits(1);
        let left = Mat::from_row_major_slice(&[u, u], 1, 2).unwrap();
        let right = Mat::from_col_major_slice(&[0.5, 0., 0.5, u, -0.5, -u, 1.5, 0.], 2, 4).unwrap();
        let mut out = Mat::zeros(1, 4);
        assert!(
            super::smith_product(
                left.as_ref(),
                right.as_ref(),
                out.as_mut(),
                |_| unreachable!()
            )
            .unwrap()
        );
        assert_eq!(out.as_ref().as_storage_slice(), &[0., u, -u, 2. * u]);
    }

    #[test]
    fn smith_doubling_distinguishes_decay_from_divergence() {
        let a = Mat::from_row_major_slice(&[2., 1., 0., 2.], 2, 2).unwrap();
        let b = Mat::identity(1, 1);
        let q = Mat::identity(2, 2);
        let c = Mat::from_col_major_slice(&[1., 0.], 2, 1).unwrap();
        let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()).unwrap();
        assert_eq!([x[(0, 0)], x[(1, 0)]], [-1., 0.]);
        assert!(matches!(
            solve_discrete_lyapunov(a.as_ref(), q.as_ref()),
            Err(Error::ConvergenceFailure { .. })
        ));
        let a = Mat::from_row_major_slice(&[0.5, 0.25, 0., 2.0_f64.powi(-20)], 2, 2).unwrap();
        let x = solve_discrete_lyapunov(a.as_ref(), q.as_ref()).unwrap();
        let ax = gemm(a.as_ref(), x.as_ref(), Par::Seq).unwrap();
        let t = gemm(ax.as_ref(), a.as_ref().transpose(), Par::Seq).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((x[(i, j)] - t[(i, j)] - q[(i, j)]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn outer_products_check_only_paired_entries_before_writes() {
        let a = Mat::from_row_major_slice(&[1., f64::MAX], 1, 2).unwrap();
        let mut b = Mat::from_row_major_slice(&[2., 1.], 1, 2).unwrap();
        let mut out = Mat::from_fn(1, 2, |_, _| 42.);
        khatri_rao_into(a.as_ref(), b.as_ref(), out.as_mut()).unwrap();
        assert_eq!(out.as_ref().as_storage_slice(), &[2., f64::MAX]);
        b[(0, 1)] = 2.;
        out.as_mut().fill(42.);
        assert!(matches!(
            khatri_rao_into(a.as_ref(), b.as_ref(), out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out.as_ref().as_storage_slice(), &[42., 42.]);
        let tiny = Mat::from_row_major_slice(&[1., f64::from_bits(1)], 1, 2).unwrap();
        let half = Mat::from_fn(1, 1, |_, _| 0.5);
        assert!(matches!(
            kronecker_into(tiny.as_ref(), half.as_ref(), out.as_mut()),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out.as_ref().as_storage_slice(), &[42., 42.]);
    }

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
    fn lyapunov_preserves_relative_asymmetry_at_tiny_scales() {
        for n in [2, 64] {
            let a = Mat::<f64>::zeros(n, n);
            let mut q = Mat::<f64>::zeros_row_major(n, n);
            let mut out = Mat::<f64>::zeros_row_major(n, n);
            let mut ws = Workspace::new();
            for value in [1e-200, f64::from_bits(1)] {
                q[(0, 1)] = value;
                for symmetric in [false, true] {
                    q[(1, 0)] = if symmetric { value } else { 0.0 };
                    let x = solve_discrete_lyapunov(a.as_ref(), q.as_ref()).unwrap();
                    out.as_mut().fill(f64::NAN);
                    solve_discrete_lyapunov_into(
                        a.as_ref(),
                        q.as_ref(),
                        out.as_mut(),
                        Par::Threads(4),
                        &mut ws,
                    )
                    .unwrap();
                    assert_eq!(x.as_ref(), q.as_ref());
                    assert_eq!(out.as_ref(), q.as_ref());
                }
            }
        }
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

        // A larger block exercises packed GEMM during doubling.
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
    fn fused_sylvester_denominators_survive_a_rounded_unit_product() {
        for p in [20, 26, 27, 40, 52] {
            let d = crate::pow2_f64(-p);
            let a = Mat::from_fn(1, 1, |_, _| 1.0 + d);
            let b = Mat::from_fn(1, 1, |_, _| 1.0 - d);
            for q in [1.0, f64::from_bits(1), -3.0] {
                let c = Mat::from_fn(1, 1, |_, _| q);
                let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()).unwrap();
                assert_eq!(x[(0, 0)], q * crate::pow2_f64(2 * p));
            }
        }
        let max = Mat::from_fn(1, 1, |_, _| f64::MAX);
        let x = solve_discrete_sylvester(max.as_ref(), max.as_ref(), max.as_ref()).unwrap();
        assert_eq!(x[(0, 0)], -1.0 / f64::MAX);
        let tiny = Mat::from_fn(1, 1, |_, _| f64::from_bits(1));
        assert!(matches!(
            solve_discrete_sylvester(max.as_ref(), max.as_ref(), tiny.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        let a = Mat::from_fn(1, 1, |_, _| 1.0 - f64::EPSILON);
        let mut out = Mat::from_fn(1, 1, |_, _| 17.0);
        assert!(matches!(
            solve_discrete_lyapunov_into(
                a.as_ref(),
                max.as_ref(),
                out.as_mut(),
                Par::Seq,
                &mut Workspace::new()
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out[(0, 0)], 17.0);
        let x = solve_discrete_lyapunov(a.as_ref(), tiny.as_ref()).unwrap();
        assert_eq!(
            x[(0, 0)],
            f64::from_bits(1) / (-a[(0, 0)]).mul_add(a[(0, 0)], 1.0)
        );
    }

    #[test]
    fn rank_one_woodbury_keeps_the_small_inverse_column() {
        let b = Mat::identity(2, 2);
        let d = Mat::identity(1, 1);
        let v = Mat::from_row_major_slice(&[1., 0.], 1, 2).unwrap();
        for p in [12, 26, 32, 52, 53, 54, 600, 1023] {
            let t = crate::pow2_f64(p);
            let u = Mat::from_row_major_slice(&[t, 0.], 2, 1).unwrap();
            let x = woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()).unwrap();
            assert_eq!(x[(0, 0)], 1.0 / (1.0 + t));
            assert_eq!(x[(1, 1)], 1.0);
            assert_eq!((x[(0, 1)], x[(1, 0)]), (0.0, 0.0));
        }
        let u = Mat::from_row_major_slice(&[-1.0, 0.0], 2, 1).unwrap();
        assert!(matches!(
            woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()),
            Err(Error::SingularMatrix { .. })
        ));
    }

    #[test]
    fn woodbury_recovers_a_cancelling_nondiagonal_minor() {
        // det B = 1. d=-2 and v=(1,1) make X00 = -1/(3*t+2).
        let b = Mat::from_row_major_slice(&[1., 1., 2., 3.], 2, 2).unwrap();
        let v = Mat::from_row_major_slice(&[1., 1.], 1, 2).unwrap();
        let d = Mat::from_fn(1, 1, |_, _| -2.0);
        for p in [54, 600, 1023] {
            let t = crate::pow2_f64(p);
            let u = Mat::from_row_major_slice(&[t, 1.], 2, 1).unwrap();
            let x = woodbury_update(b.as_ref(), u.as_ref(), d.as_ref(), v.as_ref()).unwrap();
            // vBu+d = 3*t+2, X00 numerator = -1.
            assert_eq!(x[(0, 0)], (-1.0 / 3.0) / t);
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
