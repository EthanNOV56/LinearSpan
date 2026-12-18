//! Blocked Level-3 BLAS triangular matrix equation solves (`trsm_*_in_place`) in all seven
//! left and right orientations needed by blocked Cholesky, LU, and QR factorizations.
//!
//! All diagonal pivots are validated up front before mutating `b`, every routine supports
//! arbitrary [`MatRef`]/[`MatMut`] layouts, and repeated calls perform strictly `0` heap
//! allocations after [`Workspace`] warm-up.

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, validate_square_mat,
};

use crate::blas2::{trsv_lower_validated, trsv_upper_validated, validate_triangular_pivots};
use crate::simd::gemm_dispatch;

/// Panel block size for blocked BLAS-3 triangular solves (`trsm_*`).
#[cfg(not(miri))]
pub(super) const TRSM_NB: usize = 32;
#[cfg(miri)]
pub(super) const TRSM_NB: usize = 16;

/// Apply a column-wise triangular solver `col_solve` across every column of a column-major
/// `MatMut`, returning `Ok(true)` if `b` was handled as column-major and `Ok(false)` otherwise.
fn try_solve_col_major_cols(
    mut b: MatMut<'_, f64>,
    col_solve: impl Fn(&mut [f64]) -> Result<()>,
) -> Result<bool> {
    if !b.is_col_major() {
        return Ok(false);
    }
    let m = b.nrows();
    let n = b.ncols();
    if let Some(flat) = b.try_as_col_major_slice_mut() {
        for col in flat.chunks_exact_mut(m) {
            col_solve(col)?;
        }
        return Ok(true);
    }
    if b.row_stride() != 1 && m > 1 {
        return Ok(false);
    }
    let mut rem = b;
    for _ in 0..n {
        let (mut col_view, next) = rem.split_at_col_mut(1)?;
        rem = next;
        if let Some(col) = col_view.try_as_col_major_slice_mut() {
            col_solve(col)?;
        } else {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Copy `b[k0..k0+kb, j0..j0+nb]` into a contiguous column-major stack tile, solve each column
/// with `col_solve`, and copy the solved block back into `b`.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal stack-tile TRSM helper avoids heap allocation."
)]
fn solve_diagonal_tile_in_stack(
    b: &mut MatMut<'_, f64>,
    k0: usize,
    j0: usize,
    kb: usize,
    nb: usize,
    tile: &mut [f64],
    col_solve: impl Fn(&mut [f64]) -> Result<()>,
) -> Result<()> {
    for lj in 0..nb {
        let col_off = lj * kb;
        for li in 0..kb {
            tile[col_off + li] = b[(k0 + li, j0 + lj)];
        }
    }
    for col in tile.chunks_exact_mut(kb) {
        col_solve(col)?;
    }
    for lj in 0..nb {
        let col_off = lj * kb;
        for li in 0..kb {
            b[(k0 + li, j0 + lj)] = tile[col_off + li];
        }
    }
    Ok(())
}

/// Solve a small diagonal lower-triangular block `l_blk * x_blk = b_blk` in place.
fn trsm_lower_unblocked(l: MatRef<'_, f64>, unit_diag: bool, mut b: MatMut<'_, f64>) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if try_solve_col_major_cols(b.reborrow_mut(), |col| {
        trsv_lower_validated(l, unit_diag, col)
    })? {
        return Ok(());
    }
    for i in 0..m {
        let diag = if unit_diag { 1.0 } else { l[(i, i)] };
        for j in 0..n {
            let mut sum = 0.0_f64;
            for p in 0..i {
                sum = l[(i, p)].mul_add(b[(p, j)], sum);
            }
            let val = b[(i, j)] - sum;
            b[(i, j)] = if unit_diag { val } else { val / diag };
        }
    }
    Ok(())
}

/// Solve a small diagonal upper-triangular block `u_blk * x_blk = b_blk` in place.
fn trsm_upper_unblocked(u: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if try_solve_col_major_cols(b.reborrow_mut(), |col| trsv_upper_validated(u, col))? {
        return Ok(());
    }
    for i in (0..m).rev() {
        let diag = u[(i, i)];
        for j in 0..n {
            let mut sum = 0.0_f64;
            for p in (i + 1)..m {
                sum = u[(i, p)].mul_add(b[(p, j)], sum);
            }
            b[(i, j)] = (b[(i, j)] - sum) / diag;
        }
    }
    Ok(())
}

/// Internal blocked BLAS-3 left lower-triangular solve $L X = B$ (with optional unit diagonal)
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
        return trsm_lower_unblocked(l, unit_diag, b);
    }

    if b.is_row_major() {
        let mut k0 = 0_usize;
        let mut b_rem = b;
        while k0 < m {
            let kb = (m - k0).min(TRSM_NB);
            let (mut b1, mut b2) = b_rem.split_at_row_mut(kb)?;
            let l11 = l.submatrix(k0, k0, kb, kb)?;
            trsm_lower_unblocked(l11, unit_diag, b1.reborrow_mut())?;
            let k1 = k0 + kb;
            if k1 < m {
                let l21 = l.submatrix(k1, k0, m - k1, kb)?;
                gemm_dispatch(1.0, b2.reborrow_mut(), -1.0, l21, b1.as_ref(), par, ws)?;
            }
            b_rem = b2;
            k0 = k1;
        }
        return Ok(());
    }

    let mut x1_buf = [0.0_f64; TRSM_NB * TRSM_NB];
    let mut j0 = 0_usize;
    while j0 < n {
        let nb = (n - j0).min(TRSM_NB);
        let mut k0 = 0_usize;
        while k0 < m {
            let kb = (m - k0).min(TRSM_NB);
            let k1 = k0 + kb;
            let l11 = l.submatrix(k0, k0, kb, kb)?;
            let tile = &mut x1_buf[..kb * nb];
            solve_diagonal_tile_in_stack(&mut b, k0, j0, kb, nb, tile, |col| {
                trsv_lower_validated(l11, unit_diag, col)
            })?;
            if k1 < m {
                let x1_ref = MatRef::from_col_major_slice(tile, kb, nb)?;
                let l21 = l.submatrix(k1, k0, m - k1, kb)?;
                let b2 = b.reborrow_mut().submatrix_mut(k1, j0, m - k1, nb)?;
                gemm_dispatch(1.0, b2, -1.0, l21, x1_ref, par, ws)?;
            }
            k0 = k1;
        }
        j0 += nb;
    }
    Ok(())
}

/// Internal blocked BLAS-3 left upper-triangular solve $U X = B$ assuming dimensions and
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
        return trsm_upper_unblocked(u, b);
    }

    if b.is_row_major() {
        let mut k1 = m;
        let mut b_rem = b;
        while k1 > 0 {
            let kb = k1.min(TRSM_NB);
            let k0 = k1 - kb;
            let (mut b1, mut b2) = b_rem.split_at_row_mut(k0)?;
            let u22 = u.submatrix(k0, k0, kb, kb)?;
            trsm_upper_unblocked(u22, b2.reborrow_mut())?;
            if k0 > 0 {
                let u12 = u.submatrix(0, k0, k0, kb)?;
                gemm_dispatch(1.0, b1.reborrow_mut(), -1.0, u12, b2.as_ref(), par, ws)?;
            }
            b_rem = b1;
            k1 = k0;
        }
        return Ok(());
    }

    let mut x2_buf = [0.0_f64; TRSM_NB * TRSM_NB];
    let mut j0 = 0_usize;
    while j0 < n {
        let nb = (n - j0).min(TRSM_NB);
        let mut k1 = m;
        while k1 > 0 {
            let kb = k1.min(TRSM_NB);
            let k0 = k1 - kb;
            let u22 = u.submatrix(k0, k0, kb, kb)?;
            let tile = &mut x2_buf[..kb * nb];
            solve_diagonal_tile_in_stack(&mut b, k0, j0, kb, nb, tile, |col| {
                trsv_upper_validated(u22, col)
            })?;
            if k0 > 0 {
                let x2_ref = MatRef::from_col_major_slice(tile, kb, nb)?;
                let u12 = u.submatrix(0, k0, k0, kb)?;
                let b1 = b.reborrow_mut().submatrix_mut(0, j0, k0, nb)?;
                gemm_dispatch(1.0, b1, -1.0, u12, x2_ref, par, ws)?;
            }
            k1 = k0;
        }
        j0 += nb;
    }
    Ok(())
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

/// Apply L^-1, L^-T or both to a validated RHS. The packed form keeps
/// the forward result in the same strip for the backward substitution.
fn solve_lower<const FORWARD: bool, const BACKWARD: bool>(
    l: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    if b.ncols() >= 2
        && (8..=4 * TRSM_NB).contains(&b.nrows())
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

/// Finish the bottom and right fringes of a panel. With no vector tiles
/// this is the complete scalar oracle, including for general strides.
#[inline]
fn solve_right_panel(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>, (rows, cols): (usize, usize)) {
    for j in 0..b.ncols() {
        let first = if j < cols { rows } else { 0 };
        for i in first..b.nrows() {
            let mut x = b[(i, j)];
            for p in 0..j {
                x = (-l[(j, p)]).mul_add(b[(i, p)], x);
            }
            b[(i, j)] = x / l[(j, j)];
        }
    }
}

/// Solve the right-side transposed lower-triangular system $X L^\top = B$ in place
/// (overwriting `b` with $X$). Orders through 64 use a direct, scratch-free
/// solve with ordered fused subtractions. Larger problems use the zero-copy
/// transpose equivalence $L X^\top = B^\top$ and blocked left solves.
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
    if b.ncols() <= crate::simd::TRSM_PANEL_MAX {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let (b, solved) = {
            let mut b = b;
            let solved = crate::simd::try_trsm_panel(l, b.reborrow_mut())?;
            (b, solved)
        };
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let solved = (0, 0);
        solve_right_panel(l, b, solved);
        return Ok(());
    }
    par.into()
        .run(|par| trsm_lower_left_impl(l, false, b.transpose_mut(), par, ws))
}

/// Solve the right-side upper-triangular system $X U = B$ in place (overwriting `b` with $X$)
/// via the zero-copy transpose equivalence $U^\top X^\top = B^\top$.
///
/// Performs strictly `0` heap allocations after [`Workspace`] warm-up. Used directly by
/// blocked LU and QR panel updates.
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
    par.into()
        .run(|par| trsm_lower_left_impl(u.transpose(), false, b.transpose_mut(), par, ws))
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
                super::solve_right_panel(l.as_ref(), reference.as_mut(), (0, 0));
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
            for n in [2, 5, 8, 11, 16, 17] {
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
        for &(m, nrhs) in &[(7_usize, 5_usize), (37_usize, 19_usize)] {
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

            // 1. L X = B
            let b_l = gemm(l_full.as_ref(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_cm = b_l.clone();
            let mut s_rm = b_l.to_row_major();
            trsm_lower_left_in_place(l_full.as_ref(), s_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            trsm_lower_left_in_place(l_full.as_ref(), s_rm.as_mut(), Par::Seq, &mut ws).unwrap();
            assert_mat_close(s_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 2. Unit L X = B (poisoned diagonal)
            let mut l_unit_poison = l_unit.clone();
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
            trsm_lower_t_left_in_place(l_full.as_ref(), s_lt_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_lower_t_left_in_place(l_full.as_ref(), s_lt_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_lt_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_lt_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 4. U X = B
            let b_u = gemm(u_full.as_ref(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_u_cm = b_u.clone();
            let mut s_u_rm = b_u.to_row_major();
            trsm_upper_left_in_place(u_full.as_ref(), s_u_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            trsm_upper_left_in_place(u_full.as_ref(), s_u_rm.as_mut(), Par::Seq, &mut ws).unwrap();
            assert_mat_close(s_u_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_u_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 5. U^T X = B
            let b_ut = gemm(u_full.as_ref().transpose(), x_left.as_ref(), Par::Seq).unwrap();
            let mut s_ut_cm = b_ut.clone();
            let mut s_ut_rm = b_ut.to_row_major();
            trsm_upper_t_left_in_place(u_full.as_ref(), s_ut_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_upper_t_left_in_place(u_full.as_ref(), s_ut_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_ut_cm.as_ref(), x_left.as_ref(), 1e-11);
            assert_mat_close(s_ut_rm.as_ref(), x_left.as_ref(), 1e-11);

            // 6. X L^T = B
            let b_rlt = gemm(x_right.as_ref(), l_full.as_ref().transpose(), Par::Seq).unwrap();
            let mut s_rlt_cm = b_rlt.clone();
            let mut s_rlt_rm = b_rlt.to_row_major();
            trsm_lower_t_right_in_place(l_full.as_ref(), s_rlt_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_lower_t_right_in_place(l_full.as_ref(), s_rlt_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_rlt_cm.as_ref(), x_right.as_ref(), 1e-11);
            assert_mat_close(s_rlt_rm.as_ref(), x_right.as_ref(), 1e-11);

            // 7. X U = B
            let b_ru = gemm(x_right.as_ref(), u_full.as_ref(), Par::Seq).unwrap();
            let mut s_ru_cm = b_ru.clone();
            let mut s_ru_rm = b_ru.to_row_major();
            trsm_upper_right_in_place(u_full.as_ref(), s_ru_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            trsm_upper_right_in_place(u_full.as_ref(), s_ru_rm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_close(s_ru_cm.as_ref(), x_right.as_ref(), 1e-11);
            assert_mat_close(s_ru_rm.as_ref(), x_right.as_ref(), 1e-11);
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
}
