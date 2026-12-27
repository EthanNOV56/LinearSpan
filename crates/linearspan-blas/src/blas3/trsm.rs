//! Recursive and panel-blocked Level-3 BLAS triangular matrix equation solves
//! (`trsm_*_in_place`) in all seven left and right orientations needed by blocked Cholesky,
//! LU, QR, and generalized symmetric-definite eigensolvers.
//!
//! Large problems divide recursively across the full RHS matrix so off-diagonal updates invoke
//! cache-blocked BLIS `gemm` microkernels across all RHS columns/rows at once, paired with
//! register-tiled `with_fma` / AVX2 diagonal triangular leaf kernels. All diagonal pivots are
//! validated up front before mutating `b`, unread opposite-triangle entries (`NaN` / `±Inf`) are
//! strictly untouched, every routine supports arbitrary [`MatRef`]/[`MatMut`] layouts, and
//! repeated calls perform strictly `0` heap allocations after [`Workspace`] warm-up.

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, validate_square_mat,
};

use crate::blas2::validate_triangular_pivots;
use crate::simd::{gemm_dispatch, gemm_dispatch_with_frame};

use super::gemm_workspace_bytes;
pub(super) use super::trsm_micro::TRSM_NB;
use super::trsm_micro::{
    RIGHT_DIRECT_MAX, RIGHT_PANEL_LEAF, solve_right_lower_t_panel, trsm_lower_diag_in_place,
    trsm_upper_diag_in_place,
};

/// Maximum RHS width using stack-fused `compact::solve` for single-pass left solves (`<= 128` rows).
/// Wider RHS matrices dispatch directly to recursive BLIS `gemm` + 8-wide leaf kernels (`0`-ULP
/// identical arithmetic with full `8 × 6` AVX2 off-diagonal throughput).
const COMPACT_SINGLE_MAX_COLS: usize = 16;

/// Maximum RHS width using stack-fused `compact::solve` for paired $L L^\top X = B$ solves.
const COMPACT_PAIRED_MAX_COLS: usize = 32;

/// Maximum column span staged per in-place left-TRSM GEMM update on non-row-major `b`.
#[cfg(not(miri))]
const TRSM_PANEL_COLS: usize = 512;
#[cfg(miri)]
const TRSM_PANEL_COLS: usize = 32;

/// Stack staging capacity in `f64` elements (`1024 = 8 KiB` in release/test, `256 = 2 KiB` under
/// Miri) so small and narrow left-TRSM calls require zero [`Workspace`] bytes.
#[cfg(not(miri))]
const STACK_STAGE_ELEMS: usize = 1024;
#[cfg(miri)]
const STACK_STAGE_ELEMS: usize = 256;

#[inline]
fn add_workspace_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&sum| sum <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Recursive bisection split for left-side `TRSM` (`m > TRSM_NB`), dividing near `m / 2` along
/// `TRSM_NB = 32` (`4 * MR`) boundaries so off-diagonal updates concentrate work into large BLIS
/// `gemm` panels ($O(m n \log(m / \text{NB}))$ trailing-matrix memory traffic) while matching
/// `compact::solve`'s `TRSM_NB` boundary bit-for-bit across `m <= 2 * TRSM_NB`.
#[inline]
const fn left_split(m: usize) -> usize {
    (m.div_ceil(TRSM_NB) / 2) * TRSM_NB
}

#[inline]
fn right_panel_leaf() -> usize {
    if !cfg!(miri) && crate::simd::has_avx512() {
        return crate::simd::TRSM_PANEL_MAX;
    }
    RIGHT_PANEL_LEAF
}

/// Split dimension for recursive column-major right-side `TRSM` (`n > right_panel_leaf()`).
///
/// On AVX-512, splits on multiples of `16` (fallback `8`) with leaf cap `64 == TRSM_PANEL_MAX`
/// so `N = 128, 256, 512` hit `16 x 8` ZMM tiles with zero column fringe. On AVX2/other targets,
/// splits on `24 = lcm(MR=8, NR=6)` (fallback `6`).
#[inline]
fn right_col_major_split(n: usize) -> usize {
    let half = n / 2;
    if !cfg!(miri) && crate::simd::has_avx512() {
        return if half >= 16 {
            (half / 16) * 16
        } else if half >= 8 {
            (half / 8) * 8
        } else {
            half
        };
    }
    if !cfg!(miri) && half >= 48 {
        (half / 24) * 24
    } else if half >= 6 {
        (half / 6) * 6
    } else {
        half
    }
}

/// Dispatch `C <- beta * C + alpha * A * B`, using the zero-copy transpose identity
/// $C^\top \leftarrow \beta C^\top + \alpha B^\top A^\top$ when `c` is row-major so column-major
/// BLIS microkernels write unit-strided output columns with `0`-ULP identical rounding.
#[inline]
fn gemm_auto_layout(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    if c.is_row_major() && !c.is_col_major() {
        gemm_dispatch(
            beta,
            c.transpose_mut(),
            alpha,
            b.transpose(),
            a.transpose(),
            par,
            ws,
        )
    } else {
        gemm_dispatch(beta, c, alpha, a, b, par, ws)
    }
}

#[inline]
fn gemm_frame_auto_layout(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    if c.is_row_major() && !c.is_col_major() {
        gemm_dispatch_with_frame(
            beta,
            c.transpose_mut(),
            alpha,
            b.transpose(),
            a.transpose(),
            par,
            frame,
        )
    } else {
        gemm_dispatch_with_frame(beta, c, alpha, a, b, par, frame)
    }
}

#[inline]
fn gemm_auto_bytes(m: usize, n: usize, k: usize, par: Par) -> Result<usize> {
    Ok(gemm_workspace_bytes(m, n, k, par)?.max(gemm_workspace_bytes(n, m, k, par)?))
}

#[inline]
fn copy_to_col_major_slice(dst: &mut [f64], src: MatRef<'_, f64>) {
    let (rows, cols) = src.shape();
    if let Some((data, cs)) = src.try_strided_col_major() {
        for (j, col_dst) in dst.chunks_exact_mut(rows).take(cols).enumerate() {
            col_dst.copy_from_slice(&data[j * cs..j * cs + rows]);
        }
        return;
    }
    for (j, col_dst) in dst.chunks_exact_mut(rows).take(cols).enumerate() {
        for (i, slot) in col_dst.iter_mut().enumerate() {
            *slot = src[(i, j)];
        }
    }
}

#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "Outlined stack staging isolates 8 KiB stack frame from workspace-backed panels."
)]
fn subtract_left_off_diag_stack(
    b: &mut MatMut<'_, f64>,
    src_row: usize,
    k: usize,
    dst_row: usize,
    rows: usize,
    j0: usize,
    nb: usize,
    a_off: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let elems = k * nb;
    let mut stack_buf = [0.0_f64; STACK_STAGE_ELEMS];
    let stage_slice = &mut stack_buf[..elems];
    copy_to_col_major_slice(stage_slice, b.as_ref().submatrix(src_row, j0, k, nb)?);
    let x_ref = MatRef::from_col_major_slice(stage_slice, k, nb)?;
    let dst = b.reborrow_mut().submatrix_mut(dst_row, j0, rows, nb)?;
    gemm_auto_layout(1.0, dst, -1.0, a_off, x_ref, par, ws)
}

/// Subtract `a_off * b[src_row..src_row+k, 0..n]` from `b[dst_row..dst_row+rows, 0..n]` in place
/// on non-row-major `b`, staging `b[src_row..src_row+k, j0..j0+nb]` into contiguous column-major
/// memory so BLIS `DirectColumns` streams the solved block without re-packing `B`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal left-TRSM panel update helper keeps subview coordinates in registers."
)]
fn subtract_left_off_diag_staged(
    b: &mut MatMut<'_, f64>,
    src_row: usize,
    k: usize,
    dst_row: usize,
    rows: usize,
    a_off: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = b.ncols();
    let col_b = b.is_col_major() && !b.is_row_major();
    for j0 in (0..n).step_by(TRSM_PANEL_COLS) {
        let nb = (n - j0).min(TRSM_PANEL_COLS);
        let elems = k * nb;
        if elems <= STACK_STAGE_ELEMS {
            subtract_left_off_diag_stack(b, src_row, k, dst_row, rows, j0, nb, a_off, par, ws)?;
        } else {
            let gemm_bytes = if col_b {
                gemm_workspace_bytes(rows, nb, k, par)?
            } else {
                gemm_auto_bytes(rows, nb, k, par)?
            };
            let need = add_workspace_bytes(Workspace::bytes_for::<f64>(elems)?, gemm_bytes)?;
            let frame = ws.try_scope(need)?;
            let (stage_slice, gemm_frame) = frame.try_alloc::<f64>(elems)?;
            copy_to_col_major_slice(stage_slice, b.as_ref().submatrix(src_row, j0, k, nb)?);
            let x_ref = MatRef::from_col_major_slice(stage_slice, k, nb)?;
            let dst = b.reborrow_mut().submatrix_mut(dst_row, j0, rows, nb)?;
            gemm_frame_auto_layout(1.0, dst, -1.0, a_off, x_ref, par, gemm_frame)?;
        }
    }
    Ok(())
}

/// Recursive blocked BLAS-3 left lower-triangular solve $L X = B$ (with optional unit diagonal)
/// assuming dimensions and pivots are already validated.
fn trsm_lower_left_impl(
    l: MatRef<'_, f64>,
    unit_diag: bool,
    mut b: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m <= TRSM_NB {
        return trsm_lower_diag_in_place(l, unit_diag, b);
    }

    let h = left_split(m);
    let bot = m - h;
    if b.is_row_major() {
        let (mut b1, mut b2) = b.split_at_row_mut(h)?;
        trsm_lower_left_impl(
            l.submatrix(0, 0, h, h)?,
            unit_diag,
            b1.reborrow_mut(),
            par,
            ws,
        )?;
        gemm_auto_layout(
            1.0,
            b2.reborrow_mut(),
            -1.0,
            l.submatrix(h, 0, bot, h)?,
            b1.as_ref(),
            par,
            ws,
        )?;
        return trsm_lower_left_impl(l.submatrix(h, h, bot, bot)?, unit_diag, b2, par, ws);
    }

    trsm_lower_left_impl(
        l.submatrix(0, 0, h, h)?,
        unit_diag,
        b.reborrow_mut().subrows_mut(0, h)?,
        par,
        ws,
    )?;
    let l_off = l.submatrix(h, 0, bot, h)?;
    if !crate::simd::try_trsm_left_update_avx512(&mut b, (0, h, h, bot), l_off, par, ws)? {
        subtract_left_off_diag_staged(&mut b, 0, h, h, bot, l_off, par, ws)?;
    }
    trsm_lower_left_impl(
        l.submatrix(h, h, bot, bot)?,
        unit_diag,
        b.subrows_mut(h, bot)?,
        par,
        ws,
    )
}

/// Recursive blocked BLAS-3 left upper-triangular solve $U X = B$ assuming dimensions and
/// pivots are already validated.
fn trsm_upper_left_impl(
    u: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m <= TRSM_NB {
        return trsm_upper_diag_in_place(u, b);
    }

    let bot = left_split(m);
    let top = m - bot;
    if b.is_row_major() {
        let (mut b1, mut b2) = b.split_at_row_mut(top)?;
        trsm_upper_left_impl(u.submatrix(top, top, bot, bot)?, b2.reborrow_mut(), par, ws)?;
        gemm_auto_layout(
            1.0,
            b1.reborrow_mut(),
            -1.0,
            u.submatrix(0, top, top, bot)?,
            b2.as_ref(),
            par,
            ws,
        )?;
        return trsm_upper_left_impl(u.submatrix(0, 0, top, top)?, b1, par, ws);
    }

    trsm_upper_left_impl(
        u.submatrix(top, top, bot, bot)?,
        b.reborrow_mut().subrows_mut(top, bot)?,
        par,
        ws,
    )?;
    let u_off = u.submatrix(0, top, top, bot)?;
    if !crate::simd::try_trsm_left_update_avx512(&mut b, (top, bot, 0, top), u_off, par, ws)? {
        subtract_left_off_diag_staged(&mut b, top, bot, 0, top, u_off, par, ws)?;
    }
    trsm_upper_left_impl(
        u.submatrix(0, 0, top, top)?,
        b.subrows_mut(0, top)?,
        par,
        ws,
    )
}

/// Recursive blocked BLAS-3 right transposed-lower solve $X L^\top = B$ on column-major `b`,
/// keeping `X_1` and `B_2` in their native unit-stride column-major layout and solving `<= 48`-col
/// leaves in registers via [`solve_right_lower_t_panel`].
fn trsm_right_lower_t_col_major(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if n <= right_panel_leaf() {
        return solve_right_lower_t_panel(l, b);
    }

    let h = right_col_major_split(n);
    let bot = n - h;
    let (mut b1, mut b2) = b.split_at_col_mut(h)?;
    trsm_right_lower_t_col_major(l.submatrix(0, 0, h, h)?, b1.reborrow_mut(), par, ws)?;
    gemm_dispatch(
        1.0,
        b2.reborrow_mut(),
        -1.0,
        b1.as_ref(),
        l.submatrix(h, 0, bot, h)?.transpose(),
        par,
        ws,
    )?;
    trsm_right_lower_t_col_major(l.submatrix(h, h, bot, bot)?, b2, par, ws)
}

#[inline]
fn validate_trsm_left(
    tri: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    check_pivots: bool,
    context: &str,
) -> Result<()> {
    let m = validate_square_mat(tri)?;
    if b.nrows() != m {
        return Err(Error::DimensionMismatch {
            context: format!("{context} b.nrows"),
            expected: m,
            actual: b.nrows(),
        });
    }
    if check_pivots {
        validate_triangular_pivots(tri, context)?;
    }
    Ok(())
}

#[inline]
fn validate_trsm_right(tri: MatRef<'_, f64>, b: MatRef<'_, f64>, context: &str) -> Result<()> {
    let n = validate_square_mat(tri)?;
    if b.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{context} b.ncols"),
            expected: n,
            actual: b.ncols(),
        });
    }
    validate_triangular_pivots(tri, context)
}

/// Apply L^-1, L^-T or both to a validated RHS. For narrow column-major RHS matrices up to
/// `4 * TRSM_NB`, the stack-packed strip solver fuses forward and backward substitution without
/// touching [`Workspace`]; wider RHS matrices use recursive BLIS `gemm` blocking with `0`-ULP
/// identical arithmetic.
fn solve_lower<const FORWARD: bool, const BACKWARD: bool>(
    l: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let max_compact_cols = if FORWARD && BACKWARD {
        COMPACT_PAIRED_MAX_COLS
    } else {
        COMPACT_SINGLE_MAX_COLS
    };
    if (2..=max_compact_cols).contains(&b.ncols())
        && (8..=2 * TRSM_NB).contains(&b.nrows())
        && b.is_col_major()
        // Extra lanes in a short strip cost full scalar FMA calls without SIMD.
        && crate::simd::has_avx2_fma()
        && let Some((data, ld)) = l.try_strided_col_major()
    {
        let done = super::compact::solve::<FORWARD, BACKWARD>(data, ld, b.reborrow_mut())?;
        if done == b.ncols() {
            return Ok(());
        }
        b = b.split_at_col_mut(done)?.1;
    }
    if FORWARD {
        trsm_lower_left_impl(l, false, b.reborrow_mut(), par, ws)?;
    }
    if BACKWARD {
        trsm_upper_left_impl(l.transpose(), b, par, ws)?;
    }
    Ok(())
}

/// Internal paired triangular solve for `linearspan_dense::Cholesky::solve_mat_into`.
/// Overwrites B with the solution to L Lᵀ X = B, with identical per-column
/// arithmetic to consecutive lower and transposed lower solves. The caller
/// checks finite RHS values and the final output.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] for shape mismatches, [`Error::SingularMatrix`]
/// before changing B for a zero or non-finite pivot, or [`Error::AllocationFailed`]
/// if workspace growth fails.
#[doc(hidden)]
pub fn trsm_llt_left_in_place<'exec>(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_left(l, b.as_ref(), true, "trsm_lower_left")?;
    par.into()
        .run(|par| solve_lower::<true, true>(l, b, par, ws))
}

/// Solve the lower-triangular matrix system $L X = B$ in place (overwriting `b` with $X$)
/// with strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.nrows() != l.nrows()`,
/// [`Error::SingularMatrix`] if any diagonal entry of `l` is zero or non-finite (without
/// mutating `b`), or [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_lower_left_in_place<'exec>(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_left(l, b.as_ref(), true, "trsm_lower_left")?;
    par.into()
        .run(|par| solve_lower::<true, false>(l, b, par, ws))
}

/// Solve the unit-lower-triangular matrix system $L X = B$ in place (implicit diagonal
/// $L_{ii} = 1$, never reading the diagonal or upper triangle of `l`) with strictly `0` heap
/// allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.nrows() != l.nrows()`, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_unit_lower_left_in_place<'exec>(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_left(l, b.as_ref(), false, "trsm_unit_lower_left")?;
    par.into()
        .run(|par| trsm_lower_left_impl(l, true, b, par, ws))
}

/// Solve the transposed lower-triangular matrix system $L^\top X = B$ in place (overwriting
/// `b` with $X$) with strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.nrows() != l.nrows()`,
/// [`Error::SingularMatrix`] if any diagonal entry of `l` is zero or non-finite, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_lower_t_left_in_place<'exec>(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_left(l, b.as_ref(), true, "trsm_lower_t_left")?;
    par.into()
        .run(|par| solve_lower::<false, true>(l, b, par, ws))
}

/// Solve the upper-triangular matrix system $U X = B$ in place (overwriting `b` with $X$)
/// with strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `u` is not square or `b.nrows() != u.nrows()`,
/// [`Error::SingularMatrix`] if any diagonal entry of `u` is zero or non-finite, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_upper_left_in_place<'exec>(
    u: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_left(u, b.as_ref(), true, "trsm_upper_left")?;
    par.into()
        .run(|par| solve_lower::<false, true>(u.transpose(), b, par, ws))
}

/// Solve the transposed upper-triangular matrix system $U^\top X = B$ in place (overwriting
/// `b` with $X$) with strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `u` is not square or `b.nrows() != u.nrows()`,
/// [`Error::SingularMatrix`] if any diagonal entry of `u` is zero or non-finite, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_upper_t_left_in_place<'exec>(
    u: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_left(u, b.as_ref(), true, "trsm_upper_t_left")?;
    par.into()
        .run(|par| solve_lower::<true, false>(u.transpose(), b, par, ws))
}

/// Solve the right-side transposed lower-triangular system $X L^\top = B$ in place
/// (overwriting `b` with $X$). Orders through 64 use a direct, scratch-free
/// solve with ordered fused subtractions. Larger column-major problems divide
/// recursively across `NR = 6`-aligned column panels backed by BLIS `gemm`, while
/// row-major and strided views use the zero-copy transpose equivalence $L X^\top = B^\top$.
///
/// Performs strictly `0` heap allocations after [`Workspace`] warm-up. Used directly by
/// right-looking blocked Cholesky factorizations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `l` is not square or `b.ncols() != l.nrows()`,
/// [`Error::SingularMatrix`] if any diagonal entry of `l` is zero or non-finite, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_lower_t_right_in_place<'exec>(
    l: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_right(l, b.as_ref(), "trsm_lower_t_right")?;
    if b.ncols() <= RIGHT_DIRECT_MAX {
        return solve_right_lower_t_panel(l, b);
    }
    par.into().run(|par| {
        if b.is_col_major() {
            trsm_right_lower_t_col_major(l, b, par, ws)
        } else {
            trsm_lower_left_impl(l, false, b.transpose_mut(), par, ws)
        }
    })
}

/// Solve the right-side upper-triangular system $X U = B$ in place (overwriting `b` with $X$).
///
/// Column-major operands divide recursively across `NR = 6`-aligned column panels via
/// $X (U^\top)^\top = B$; row-major and strided views use the zero-copy transpose equivalence
/// $U^\top X^\top = B^\top$. Performs strictly `0` heap allocations after [`Workspace`] warm-up.
/// Used directly by blocked LU and QR panel updates.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `u` is not square or `b.ncols() != u.nrows()`,
/// [`Error::SingularMatrix`] if any diagonal entry of `u` is zero or non-finite, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn trsm_upper_right_in_place<'exec>(
    u: MatRef<'_, f64>,
    b: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    validate_trsm_right(u, b.as_ref(), "trsm_upper_right")?;
    if b.ncols() <= right_panel_leaf() {
        return solve_right_lower_t_panel(u.transpose(), b);
    }
    par.into().run(|par| {
        if b.is_col_major() {
            trsm_right_lower_t_col_major(u.transpose(), b, par, ws)
        } else {
            trsm_lower_left_impl(u.transpose(), false, b.transpose_mut(), par, ws)
        }
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{
        trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsm_lower_t_right_in_place,
        trsm_unit_lower_left_in_place, trsm_upper_left_in_place, trsm_upper_right_in_place,
        trsm_upper_t_left_in_place,
    };
    use crate::blas3::gemm;
    use crate::blas3::trsm_micro::solve_right_panel_fringe;

    #[test]
    fn right_panel_matches_ordered_subtractions_on_padded_and_special_inputs() {
        use linearspan_core::MatMut;
        let cases: &[(usize, usize)] = if cfg!(miri) {
            &[(8, 6), (9, 13)]
        } else {
            &[
                (0, 7),
                (1, 6),
                (7, 5),
                (8, 6),
                (9, 13),
                (15, 17),
                (16, 18),
                (33, 48),
                (65, 64),
            ]
        };
        let sentinel = f64::from_bits(f64::NAN.to_bits() + 71);
        let tiny = f64::from_bits(1);
        let special = [
            0.,
            -0.,
            tiny,
            -tiny,
            f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &(rows, width) in cases {
            for extreme in [false, true] {
                let l = Mat::from_fn_row_major(width, width, |i, j| {
                    if i < j {
                        f64::NAN
                    } else if i == j {
                        if extreme && i == 0 {
                            tiny
                        } else {
                            1.25 + i as f64 / 7.0
                        }
                    } else {
                        (((i * 7 + j * 17) % 31) as f64 - 15.) / 103.
                    }
                });
                let mut reference = Mat::from_fn_row_major(rows, width, |i, j| {
                    if extreme {
                        special[(i + 3 * j) % special.len()]
                    } else {
                        ((i * 37 + j * 101) % 157) as f64 / 67. - 1.
                    }
                });
                let ld = rows + 3;
                let mut buf = vec![sentinel; 1 + ld * width];
                for j in 0..width {
                    for i in 0..rows {
                        buf[1 + j * ld + i] = reference[(i, j)];
                    }
                }
                solve_right_panel_fringe(l.as_ref(), reference.as_mut(), (0, 0));
                let b = MatMut::from_strided_slice_mut(&mut buf[1..], rows, width, 1, ld).unwrap();
                let mut ws = Workspace::new();
                trsm_lower_t_right_in_place(l.as_ref(), b, Par::Threads(4), &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), 0);
                assert_eq!(buf[0].to_bits(), sentinel.to_bits());
                for (j, col) in buf[1..].chunks_exact(ld).enumerate() {
                    for (i, &got) in col[..rows].iter().enumerate() {
                        let expected = reference[(i, j)];
                        assert!(
                            got.to_bits() == expected.to_bits()
                                || (got.is_nan() && expected.is_nan()),
                            "rows={rows} width={width} at ({i},{j}): {got} vs {expected}"
                        );
                    }
                    assert!(
                        col[rows..]
                            .iter()
                            .all(|v| v.to_bits() == sentinel.to_bits())
                    );
                }
            }
        }
    }

    fn assert_mat_close(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: f64) {
        assert_eq!(a.shape(), b.shape());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!(
                    (a[(i, j)] - b[(i, j)]).abs() <= tol,
                    "mismatch at ({i}, {j}): {} vs {}",
                    a[(i, j)],
                    b[(i, j)]
                );
            }
        }
    }

    #[test]
    fn packed_left_solves_match_column_order_and_preserve_padding() {
        use linearspan_core::MatMut;
        let tiny = f64::from_bits(1);
        let poison = f64::from_bits(f64::NAN.to_bits() + 37);
        let sizes: &[usize] = if cfg!(miri) {
            &[8, 19]
        } else {
            &[8, 15, 16, 31, 32, 33, 39, 64, 65, 95, 96, 113, 128]
        };
        for &m in sizes {
            let l = Mat::from_fn(m, m, |i, j| {
                if i < j {
                    poison
                } else if i == j {
                    if j % 2 == 0 { 1.25 } else { -0.75 }
                } else {
                    (((i * 7 + j * 3) % 17) as f64 - 8.) / 64.
                }
            });
            for n in [2, 5, 8, 11, 16, 17, 33] {
                let ld = m + 3;
                let mut buf = vec![poison; 1 + ld * n];
                let mut reference = Mat::from_fn(m, n, |i, j| {
                    if i < j {
                        if i % 2 == 0 { -0. } else { 0. }
                    } else if i == j {
                        1.
                    } else if j % 2 == 0 {
                        tiny
                    } else {
                        ((i * 5 + j * 11) % 13) as f64 - 6.
                    }
                });
                for j in 0..n {
                    for i in 0..m {
                        buf[1 + j * ld + i] = reference[(i, j)];
                    }
                }
                let mut ws = Workspace::new();
                super::trsm_lower_left_impl(
                    l.as_ref(),
                    false,
                    reference.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                super::trsm_upper_left_impl(
                    l.as_ref().transpose(),
                    reference.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                let rhs = MatMut::from_strided_slice_mut(&mut buf[1..], m, n, 1, ld).unwrap();
                super::trsm_llt_left_in_place(l.as_ref(), rhs, Par::Seq, &mut ws).unwrap();
                assert_eq!(buf[0].to_bits(), poison.to_bits());
                for (j, col) in buf[1..].chunks_exact(ld).enumerate() {
                    for (i, &value) in col[..m].iter().enumerate() {
                        assert_eq!(
                            value.to_bits(),
                            reference[(i, j)].to_bits(),
                            "m={m} n={n} ({i},{j})"
                        );
                    }
                    assert!(col[m..].iter().all(|x| x.to_bits() == poison.to_bits()));
                }
            }
        }
    }

    #[test]
    fn paired_left_solve_validates_all_pivots_and_replays_overflow() {
        let mut ws = Workspace::new();
        let mut l = Mat::from_fn(12, 12, |i, j| f64::from(i == j));
        let mut rhs = Mat::from_fn(12, 13, |i, j| if j >= 8 && i == 2 { f64::MAX } else { 1. });
        l[(10, 10)] = -0.;
        let before = rhs.clone();
        assert!(matches!(
            super::trsm_llt_left_in_place(l.as_ref(), rhs.as_mut(), Par::Seq, &mut ws),
            Err(Error::SingularMatrix { .. })
        ));
        assert_eq!(
            rhs.try_as_col_major_slice(),
            before.try_as_col_major_slice()
        );
        l[(10, 10)] = 1.;
        l[(2, 2)] = 0.5;
        let mut expected = before;
        super::trsm_lower_left_impl(l.as_ref(), false, expected.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        super::trsm_upper_left_impl(l.as_ref().transpose(), expected.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        super::trsm_llt_left_in_place(l.as_ref(), rhs.as_mut(), Par::Seq, &mut ws).unwrap();
        for j in 0..rhs.ncols() {
            for i in 0..rhs.nrows() {
                let (x, y) = (rhs[(i, j)], expected[(i, j)]);
                assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
            }
        }
    }

    #[test]
    fn trsm_all_seven_variants_blocked_and_unblocked_across_layouts() {
        let mut ws = Workspace::new();
        let cases: &[(usize, usize)] = if cfg!(miri) {
            &[(7, 5), (37, 19)]
        } else {
            &[
                (7, 5),
                (37, 19),
                (63, 35),
                (65, 33),
                (127, 45),
                (129, 67),
                (163, 53),
            ]
        };
        for &(m, nrhs) in cases {
            let l_full = Mat::from_fn(m, m, |i, j| {
                if i < j {
                    0.0
                } else if i == j {
                    4.0 + ((i % 5) as f64) * 0.5
                } else {
                    (((i + j) % 7) as f64 - 3.0) * 0.03
                }
            });
            let mut l_unit = l_full.clone();
            for i in 0..m {
                l_unit[(i, i)] = 1.0;
            }
            let u_full = l_full.as_ref().transpose().to_owned_mat();

            let x_left = Mat::from_fn(m, nrhs, |i, j| ((i * 3 + j) as f64) * 0.1 - 1.0);
            let x_right = Mat::from_fn(nrhs, m, |i, j| ((i + j * 2) as f64) * 0.1 - 0.5);

            // Poison opposite triangles to verify unread-triangle isolation across all recursion levels.
            let mut l_poison = l_full.clone();
            let mut u_poison = u_full.clone();
            for i in 0..m {
                for j in (i + 1)..m {
                    l_poison[(i, j)] = f64::NAN;
                    u_poison[(j, i)] = f64::NEG_INFINITY;
                }
            }

            // 1. L X = B (+ 1T == 4T bitwise determinism)
            let b_l = gemm(l_full.as_ref(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_cm = b_l.clone();
            let mut s_cm_par = b_l.clone();
            let mut s_rm = b_l.to_row_major();
            trsm_lower_left_in_place(l_poison.as_ref(), s_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            trsm_lower_left_in_place(
                l_poison.as_ref(),
                s_cm_par.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            trsm_lower_left_in_place(l_poison.as_ref(), s_rm.as_mut(), Par::Seq, &mut ws).unwrap();
            assert_mat_close(s_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_rm.as_ref(), x_left.as_ref(), 1e-11);
            for j in 0..nrhs {
                for i in 0..m {
                    assert_eq!(s_cm[(i, j)].to_bits(), s_cm_par[(i, j)].to_bits());
                }
            }

            // 2. Unit L X = B (poisoned diagonal + upper)
            let mut l_unit_poison = l_poison.clone();
            for i in 0..m {
                l_unit_poison[(i, i)] = f64::NAN;
            }
            let b_ul = gemm(l_unit.as_ref(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_ul_cm = b_ul.clone();
            let mut s_ul_rm = b_ul.to_row_major();
            trsm_unit_lower_left_in_place(
                l_unit_poison.as_ref(),
                s_ul_cm.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            trsm_unit_lower_left_in_place(
                l_unit_poison.as_ref(),
                s_ul_rm.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_mat_close(s_ul_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_ul_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 3. L^T X = B
            let b_lt = gemm(l_full.as_ref().transpose(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_lt_cm = b_lt.clone();
            let mut s_lt_rm = b_lt.to_row_major();
            trsm_lower_t_left_in_place(l_poison.as_ref(), s_lt_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_lower_t_left_in_place(l_poison.as_ref(), s_lt_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_lt_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_lt_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 4. U X = B
            let b_u = gemm(u_full.as_ref(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_u_cm = b_u.clone();
            let mut s_u_rm = b_u.to_row_major();
            trsm_upper_left_in_place(u_poison.as_ref(), s_u_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_upper_left_in_place(u_poison.as_ref(), s_u_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_u_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_u_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 5. U^T X = B
            let b_ut = gemm(u_full.as_ref().transpose(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_ut_cm = b_ut.clone();
            let mut s_ut_rm = b_ut.to_row_major();
            trsm_upper_t_left_in_place(u_poison.as_ref(), s_ut_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_upper_t_left_in_place(u_poison.as_ref(), s_ut_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_ut_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_ut_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 6. X L^T = B (+ 1T == 4T bitwise determinism)
            let b_rlt = gemm(x_right.as_ref(), l_full.as_ref().transpose(), Par::Seq).unwrap();
            let mut s_rlt_cm = b_rlt.clone();
            let mut s_rlt_par = b_rlt.clone();
            let mut s_rlt_rm = b_rlt.to_row_major();
            trsm_lower_t_right_in_place(l_poison.as_ref(), s_rlt_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_lower_t_right_in_place(
                l_poison.as_ref(),
                s_rlt_par.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            trsm_lower_t_right_in_place(l_poison.as_ref(), s_rlt_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_rlt_cm.as_ref(), x_right.as_ref(), 1e-11);
            assert_mat_close(s_rlt_rm.as_ref(), x_right.as_ref(), 1e-11);
            for j in 0..m {
                for i in 0..nrhs {
                    assert_eq!(s_rlt_cm[(i, j)].to_bits(), s_rlt_par[(i, j)].to_bits());
                }
            }

            // 7. X U = B (+ 1T == 4T bitwise determinism)
            let b_ru = gemm(x_right.as_ref(), u_full.as_ref(), Par::Seq).unwrap();
            let mut s_ru_cm = b_ru.clone();
            let mut s_ru_par = b_ru.clone();
            let mut s_ru_rm = b_ru.to_row_major();
            trsm_upper_right_in_place(u_poison.as_ref(), s_ru_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_upper_right_in_place(
                u_poison.as_ref(),
                s_ru_par.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            trsm_upper_right_in_place(u_poison.as_ref(), s_ru_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_ru_cm.as_ref(), x_right.as_ref(), 1e-11);
            assert_mat_close(s_ru_rm.as_ref(), x_right.as_ref(), 1e-11);
            for j in 0..m {
                for i in 0..nrhs {
                    assert_eq!(s_ru_cm[(i, j)].to_bits(), s_ru_par[(i, j)].to_bits());
                }
            }
        }

        // Singular pivot fails closed without mutating B.
        let mut sing = Mat::identity(4, 4);
        sing[(2, 2)] = 0.0;
        let orig_b = Mat::from_fn(4, 3, |i, j| (i + j + 1) as f64);
        let mut b_mut = orig_b.clone();
        assert!(matches!(
            trsm_lower_left_in_place(sing.as_ref(), b_mut.as_mut(), Par::Seq, &mut ws),
            Err(Error::SingularMatrix { .. })
        ));
        assert_eq!(b_mut, orig_b);
    }

    #[test]
    fn trsm_small_orders_1_to_33_zero_alloc_across_layouts_and_signed_zeros() {
        let mut ws = Workspace::new();
        let orders: Vec<usize> = if cfg!(miri) {
            vec![1, 4, 7, 8, 15, 16, 17, 20]
        } else {
            (1..=33).collect()
        };
        for d in orders {
            let l_clean = Mat::from_fn(d, d, |i, j| {
                if i < j {
                    0.0
                } else if i == j {
                    3.0 + ((i * 3) % 5) as f64 * 0.5
                } else {
                    (((i * 5 + j * 7) % 13) as f64 - 6.0) * 0.04
                }
            });
            let mut l_poison = l_clean.clone();
            for i in 0..d {
                for j in (i + 1)..d {
                    l_poison[(i, j)] = f64::NAN;
                }
            }
            let l_poison_rm = l_poison.to_row_major();
            let u_clean = l_clean.as_ref().transpose().to_owned_mat();
            let u_poison = l_poison.as_ref().transpose().to_owned_mat();

            let x = Mat::from_fn(d, d, |i, j| {
                if i < j && j % 3 == 0 {
                    -0.0
                } else {
                    ((i * 7 + j * 11 + 1) % 19) as f64 * 0.125 - 1.0
                }
            });

            let b_l = gemm(l_clean.as_ref(), x.as_ref(), Par::Seq).unwrap();
            let b_lt = gemm(l_clean.as_ref().transpose(), x.as_ref(), Par::Seq).unwrap();
            let b_rlt = gemm(x.as_ref(), l_clean.as_ref().transpose(), Par::Seq).unwrap();
            let b_ru = gemm(x.as_ref(), u_clean.as_ref(), Par::Seq).unwrap();

            for l_view in [l_poison.as_ref(), l_poison_rm.as_ref()] {
                let mut s_cm = b_l.clone();
                let mut s_rm = b_l.to_row_major();
                trsm_lower_left_in_place(l_view, s_cm.as_mut(), Par::Seq, &mut ws).unwrap();
                trsm_lower_left_in_place(l_view, s_rm.as_mut(), Par::Seq, &mut ws).unwrap();
                assert_mat_close(s_cm.as_ref(), x.as_ref(), 1e-11);
                assert_mat_close(s_rm.as_ref(), x.as_ref(), 1e-11);

                let mut st_cm = b_lt.clone();
                let mut st_rm = b_lt.to_row_major();
                trsm_lower_t_left_in_place(l_view, st_cm.as_mut(), Par::Seq, &mut ws).unwrap();
                trsm_lower_t_left_in_place(l_view, st_rm.as_mut(), Par::Seq, &mut ws).unwrap();
                assert_mat_close(st_cm.as_ref(), x.as_ref(), 1e-11);
                assert_mat_close(st_rm.as_ref(), x.as_ref(), 1e-11);

                let mut sr_cm = b_rlt.clone();
                let mut sr_rm = b_rlt.to_row_major();
                trsm_lower_t_right_in_place(l_view, sr_cm.as_mut(), Par::Seq, &mut ws).unwrap();
                trsm_lower_t_right_in_place(l_view, sr_rm.as_mut(), Par::Seq, &mut ws).unwrap();
                assert_mat_close(sr_cm.as_ref(), x.as_ref(), 1e-11);
                assert_mat_close(sr_rm.as_ref(), x.as_ref(), 1e-11);
            }

            let mut su_cm = b_ru.clone();
            let mut su_rm = b_ru.to_row_major();
            trsm_upper_right_in_place(u_poison.as_ref(), su_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_upper_right_in_place(u_poison.as_ref(), su_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(su_cm.as_ref(), x.as_ref(), 1e-11);
            assert_mat_close(su_rm.as_ref(), x.as_ref(), 1e-11);

            if d <= super::TRSM_NB {
                assert_eq!(ws.capacity_bytes(), 0);
            }
        }
    }
}
