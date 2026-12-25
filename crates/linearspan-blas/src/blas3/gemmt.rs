//! Blocked Level-3 BLAS triangular-output matrix-matrix multiplication (`gemmt_lower_*` and
//! `gemmt_upper_*`):
//!
//! - Lower-triangular update: $C_{ij} \leftarrow \beta C_{ij} + \alpha (A B)_{ij}$ for $i \ge j$
//!   ([`gemmt_lower_into`], [`gemmt_lower_into_with_frame`]).
//! - Upper-triangular update: $C_{ij} \leftarrow \beta C_{ij} + \alpha (A B)_{ij}$ for $i \le j$
//!   ([`gemmt_upper_into`], [`gemmt_upper_into_with_frame`]).
//!
//! Exploits panel-blocked triangular partitioning (`PANEL_NB = 48`, `LEAF_NB = 24 = lcm(MR=8, NR=6)`)
//! so each outer strip packs `B` (or `A` for row-major `C`) at most once and off-diagonal
//! rectangles execute directly inside full BLIS / streaming SIMD `gemm` microkernels (~50% fewer
//! FLOPs than full `gemm`), while strictly isolating the unread opposite strict triangle from
//! `NaN`/`±Inf` bit patterns, ignoring old `C` entries when `beta == 0.0`, preserving `0`-ULP
//! `1T == NT` determinism, and performing strictly `0` heap allocations with a warmed
//! [`Workspace`] or pre-sized [`WorkspaceFrame`].

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    exact::sum_triple_products, validate_finite_slice_named, validate_square_mat,
};

use crate::products::{ordinary, ordinary_matrix};
use crate::simd::gemm_dispatch_with_frame;

use super::{check_factor_size, gemm_workspace_bytes};

/// Base diagonal leaf block size: `24 = lcm(MR=8, NR=6)` in production (`> 16` so AVX2 panels run
/// full `8 × 6` register tiles with zero remainder strips and zero scalar micro-packing), `8` under
/// Miri to exercise multi-panel blocking on compact matrices.
#[cfg(not(miri))]
const LEAF_NB: usize = 24;
#[cfg(miri)]
const LEAF_NB: usize = 8;

/// Outer panel width (`48 = 2 * LEAF_NB` in production, `16 = 2 * LEAF_NB` under Miri): each panel
/// packs `B` (col-major) or `A` (row-major) once for the entire trailing rectangle and splits its
/// diagonal block at most once into two `LEAF_NB` leaves + one `LEAF_NB` off-diagonal tile.
const PANEL_NB: usize = 2 * LEAF_NB;

#[inline]
fn gemmt_workspace_bytes_par(n: usize, k: usize, par: Par) -> Result<usize> {
    if n == 0 || k == 0 {
        return Ok(0);
    }
    if n <= LEAF_NB {
        return gemm_workspace_bytes(n, n, k, Par::Seq);
    }
    let diag_leaf = gemm_workspace_bytes(LEAF_NB, LEAF_NB, k, par)?;
    if n <= PANEL_NB {
        let rem = n - LEAF_NB;
        let d_lo = gemm_workspace_bytes(rem, LEAF_NB, k, par)?;
        let d_up = gemm_workspace_bytes(LEAF_NB, rem, k, par)?;
        return Ok(diag_leaf.max(d_lo).max(d_up));
    }
    let trail = n - PANEL_NB;
    let off_col = gemm_workspace_bytes(trail, PANEL_NB, k, par)?;
    let off_row = gemm_workspace_bytes(PANEL_NB, trail, k, par)?;
    Ok(off_col.max(off_row).max(diag_leaf))
}

/// Sufficient 64-byte aligned scratch capacity in bytes for [`gemmt_lower_into_with_frame`] and
/// [`gemmt_upper_into_with_frame`] on an `n × n` destination and reduction depth `k` (`a` of shape
/// `n × k`, `b` of shape `k × n`) under execution policy `par`.
///
/// Covers both lower and upper output triangles, arbitrary operand/output layouts, scalar and SIMD
/// backends, and all smaller orders `n' <= n` and depths `k' <= k` in the same execution context.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
pub fn gemmt_workspace_bytes<'exec>(
    n: usize,
    k: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    par.into().run(|par| gemmt_workspace_bytes_par(n, k, par))
}

/// Scan only the upper triangle (`0 <= i <= j < n`) of `a`, reporting canonical column-major
/// indices `j * n + i` on any non-finite entry without touching the strict lower triangle (`i > j`).
fn ordinary_upper_matrix(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if a.is_empty() || crate::simd::scan_fast_path::<true>(a.transpose(), true) {
        return Ok(true);
    }
    let n = a.nrows();
    let mut normal = true;
    for j in 0..n {
        for i in 0..=j {
            let x = a[(i, j)];
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * n + i,
                });
            }
            normal &= ordinary(x);
        }
    }
    Ok(normal)
}

/// Zero or scale only the active triangle of `c`, leaving the strict opposite triangle untouched.
fn scale_or_zero_triangle<const LOWER: bool>(mut c: MatMut<'_, f64>, beta: f64) {
    let n = c.nrows();
    if n == 0 {
        return;
    }
    if beta == 0.0 {
        for j in 0..n {
            let (r0, len) = if LOWER { (j, n - j) } else { (0, j + 1) };
            if let Some(col_s) = c.col_slice_mut(r0, j, len) {
                col_s.fill(0.0);
            } else {
                for i in r0..r0 + len {
                    c[(i, j)] = 0.0;
                }
            }
        }
    } else if beta != 1.0 {
        for j in 0..n {
            let (r0, len) = if LOWER { (j, n - j) } else { (0, j + 1) };
            if let Some(col_s) = c.col_slice_mut(r0, j, len) {
                crate::simd::scal_dispatch(beta, col_s);
            } else {
                for i in r0..r0 + len {
                    c[(i, j)] *= beta;
                }
            }
        }
    }
}

/// Two-pass exact triple-product fallback on the active triangle only (`LOWER = true`: `i >= j`;
/// `LOWER = false`: `i <= j`). Detects overflow or nonzero underflow on pass 1 before any write.
#[cold]
fn exact_gemmt<const LOWER: bool>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let n = c.nrows();
    let k = if alpha == 0.0 { 0 } else { a.ncols() };
    for commit in [false, true] {
        for j in 0..n {
            let range = if LOWER { j..n } else { 0..j + 1 };
            for i in range {
                if k == 0 && beta != 0.0 && c[(i, j)] == 0.0 {
                    if commit {
                        c[(i, j)] *= beta;
                    }
                    continue;
                }
                let old = (beta != 0.0).then(|| [beta, c[(i, j)], 1.0]);
                let terms = (0..k).map(|p| [alpha, a[(i, p)], b[(p, j)]]);
                let value = sum_triple_products(terms.chain(old))?;
                if commit {
                    c[(i, j)] = value;
                }
            }
        }
    }
    Ok(())
}

/// Leaf diagonal update for `n <= LEAF_NB`: evaluates the compact `n × n` tile via SIMD/scalar
/// `gemm_dispatch_with_frame` on an L1-resident stack buffer (`<= 4.5 KiB`) with zero strict-upper
/// reads or writes on `c`.
fn gemmt_lower_leaf(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = c.nrows();
    let mut tmp = [0.0_f64; LEAF_NB * LEAF_NB];
    let tile = &mut tmp[..n * n];

    if c.is_row_major() && !c.is_col_major() {
        if beta != 0.0 {
            if let Some((src, rs)) = c.as_ref().try_strided_row_major() {
                for i in 0..n {
                    tile[i * n..i * n + i + 1].copy_from_slice(&src[i * rs..i * rs + i + 1]);
                }
            } else {
                for i in 0..n {
                    for j in 0..=i {
                        tile[i * n + j] = c[(i, j)];
                    }
                }
            }
        }
        {
            let tmp_mat = MatMut::from_row_major_slice_mut(tile, n, n)?;
            gemm_dispatch_with_frame(beta, tmp_mat, alpha, a, b, Par::Seq, frame)?;
        }
        let mut c_t = c.transpose_mut();
        for i in 0..n {
            if let Some(row_dst) = c_t.col_slice_mut(0, i, i + 1) {
                row_dst.copy_from_slice(&tile[i * n..i * n + i + 1]);
            } else {
                for j in 0..=i {
                    c_t[(j, i)] = tile[i * n + j];
                }
            }
        }
        return Ok(());
    }

    if beta != 0.0 {
        if let Some((src, cs)) = c.as_ref().try_strided_col_major() {
            for j in 0..n {
                tile[j * n + j..j * n + n].copy_from_slice(&src[j * cs + j..j * cs + n]);
            }
        } else {
            for j in 0..n {
                for i in j..n {
                    tile[j * n + i] = c[(i, j)];
                }
            }
        }
    }

    {
        let tmp_mat = MatMut::from_col_major_slice_mut(tile, n, n)?;
        gemm_dispatch_with_frame(beta, tmp_mat, alpha, a, b, Par::Seq, frame)?;
    }

    for j in 0..n {
        if let Some(col_dst) = c.col_slice_mut(j, j, n - j) {
            col_dst.copy_from_slice(&tile[j * n + j..j * n + n]);
        } else {
            for i in j..n {
                c[(i, j)] = tile[j * n + i];
            }
        }
    }
    Ok(())
}

/// Update an `nb × nb` (`nb <= PANEL_NB = 2 * LEAF_NB`) diagonal block in the lower triangle.
fn gemmt_lower_diag_panel(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = c.nrows();
    if n == 0 {
        return Ok(());
    }
    if n <= LEAF_NB {
        return gemmt_lower_leaf(beta, c, alpha, a, b, frame);
    }
    let rem = n - LEAF_NB;
    let (a1, a2) = (a.subrows(0, LEAF_NB)?, a.subrows(LEAF_NB, rem)?);
    let (b1, b2) = (b.subcols(0, LEAF_NB)?, b.subcols(LEAF_NB, rem)?);

    let c21 = c.reborrow_mut().submatrix_mut(LEAF_NB, 0, rem, LEAF_NB)?;
    gemm_dispatch_with_frame(beta, c21, alpha, a2, b1, par, frame.reborrow())?;
    let c11 = c.reborrow_mut().submatrix_mut(0, 0, LEAF_NB, LEAF_NB)?;
    gemmt_lower_leaf(beta, c11, alpha, a1, b1, frame.reborrow())?;
    let c22 = c.submatrix_mut(LEAF_NB, LEAF_NB, rem, rem)?;
    gemmt_lower_leaf(beta, c22, alpha, a2, b2, frame)
}

/// Panel-blocked lower-triangular GEMMT on validated `all_ordinary` active operands.
///
/// Packs each `PANEL_NB = 48` column strip of `B` (or row strip of `A` when `c` is row-major) at
/// most once across the entire trailing matrix, always executing the widest off-diagonal rectangle
/// first so workspace capacity is verified before any output write.
fn gemmt_lower_blocked(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = c.nrows();
    if n <= PANEL_NB {
        return gemmt_lower_diag_panel(beta, c, alpha, a, b, par, frame);
    }

    if c.is_row_major() && !c.is_col_major() {
        // Sweep row panels from bottom (`widest off-diagonal rectangle`) to top so the peak scratch
        // request runs on iteration 0 before any entry of `C` is modified.
        let num_panels = n.div_ceil(PANEL_NB);
        for p in (0..num_panels).rev() {
            let i0 = p * PANEL_NB;
            let nb = (n - i0).min(PANEL_NB);
            let a_pan = a.subrows(i0, nb)?;
            if i0 > 0 {
                let b_left = b.subcols(0, i0)?;
                let c_off = c.reborrow_mut().submatrix_mut(i0, 0, nb, i0)?;
                gemm_dispatch_with_frame(beta, c_off, alpha, a_pan, b_left, par, frame.reborrow())?;
            }
            let b_diag = b.subcols(i0, nb)?;
            let c_diag = c.reborrow_mut().submatrix_mut(i0, i0, nb, nb)?;
            gemmt_lower_diag_panel(beta, c_diag, alpha, a_pan, b_diag, par, frame.reborrow())?;
        }
        return Ok(());
    }

    // Column-major / general strided: sweep column panels left-to-right (`j0 = 0` has the tallest
    // off-diagonal rectangle `(n - PANEL_NB) × PANEL_NB`, executing first before any write).
    let mut j0 = 0_usize;
    while j0 < n {
        let nb = (n - j0).min(PANEL_NB);
        let j1 = j0 + nb;
        let b_pan = b.subcols(j0, nb)?;
        if j1 < n {
            let a_bot = a.subrows(j1, n - j1)?;
            let c_off = c.reborrow_mut().submatrix_mut(j1, j0, n - j1, nb)?;
            gemm_dispatch_with_frame(beta, c_off, alpha, a_bot, b_pan, par, frame.reborrow())?;
        }
        let a_diag = a.subrows(j0, nb)?;
        let c_diag = c.reborrow_mut().submatrix_mut(j0, j0, nb, nb)?;
        gemmt_lower_diag_panel(beta, c_diag, alpha, a_diag, b_pan, par, frame.reborrow())?;
        j0 = j1;
    }
    Ok(())
}

fn validate_gemmt_shapes(
    c: MatRef<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<usize> {
    let n = validate_square_mat(c)?;
    if a.nrows() != n {
        return Err(Error::DimensionMismatch {
            context: "gemmt a.nrows vs c.nrows".to_owned(),
            expected: n,
            actual: a.nrows(),
        });
    }
    if b.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "gemmt b.ncols vs c.ncols".to_owned(),
            expected: n,
            actual: b.ncols(),
        });
    }
    if a.ncols() != b.nrows() {
        return Err(Error::DimensionMismatch {
            context: "gemmt inner dimension (a.ncols vs b.nrows)".to_owned(),
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    check_factor_size(a)?;
    check_factor_size(b)?;
    Ok(n)
}

fn checked_gemmt_with_frame<const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = validate_gemmt_shapes(c.as_ref(), a, b)?;
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    if n == 0 {
        return Ok(());
    }

    let k = a.ncols();
    let active = alpha != 0.0 && k != 0;
    let ord_a = if active {
        ordinary_matrix("a", a, false)?
    } else {
        true
    };
    let ord_b = if active {
        ordinary_matrix("b", b, false)?
    } else {
        true
    };
    let ord_c = if beta != 0.0 {
        if LOWER {
            ordinary_matrix("c", c.as_ref(), true)?
        } else {
            ordinary_upper_matrix("c", c.as_ref())?
        }
    } else {
        true
    };

    if !active {
        if beta == 0.0 || (ordinary(beta) && ord_c) {
            scale_or_zero_triangle::<LOWER>(c, beta);
            return Ok(());
        }
        return exact_gemmt::<LOWER>(beta, c, 0.0, a, b);
    }

    let all_ordinary =
        ordinary(alpha) && ord_a && ord_b && (beta == 0.0 || (ordinary(beta) && ord_c));
    if !all_ordinary {
        return exact_gemmt::<LOWER>(beta, c, alpha, a, b);
    }

    // Preflight the peak runtime scratch bytes when `n` lies in a partial tail window where a
    // `LEAF_NB × LEAF_NB` diagonal leaf could exceed the first off-diagonal strip (`rem < LEAF_NB`),
    // ensuring insufficient frames always fail before mutating `C`.
    if !crate::simd::has_avx2_fma() || (n > LEAF_NB && n < PANEL_NB + LEAF_NB) {
        let need_bytes = if crate::simd::has_avx2_fma() {
            Workspace::bytes_for::<f64>(crate::simd::simd_scratch_elems(
                LEAF_NB,
                LEAF_NB,
                k,
                Par::Seq,
                false,
            ))?
        } else {
            gemmt_workspace_bytes_par(n, k, par)?
        };
        if need_bytes > 0 {
            let _ = frame.reborrow().try_alloc::<u8>(need_bytes)?;
        }
    }

    if LOWER {
        gemmt_lower_blocked(beta, c, alpha, a, b, par, frame)
    } else {
        // `(C^T)_lower = beta * (C^T)_lower + alpha * B^T * A^T` updates strictly `i <= j` of `C`.
        gemmt_lower_blocked(
            beta,
            c.transpose_mut(),
            alpha,
            b.transpose(),
            a.transpose(),
            par,
            frame,
        )
    }
}

fn run_gemmt_exec<'exec, const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    par.into()
        .run(|par| checked_gemmt_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame))
}

/// Compute the lower-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le j \le i < n$
/// using a caller-provided [`WorkspaceFrame`].
///
/// Exploits ~50% FLOP reduction relative to full [`super::gemm_into_with_frame`] via panel-blocked
/// triangular partitioning (`PANEL_NB = 48`, `LEAF_NB = 24`). Entries in the strict upper triangle ($i < j$) of `c`
/// are never read or written (even if populated with `NaN` or `±Inf`), and when `beta == 0.0`
/// pre-existing entries in the lower triangle of `c` are overwritten without reading. Reserve
/// [`gemmt_workspace_bytes`] bytes for `frame` to guarantee strictly `0` heap allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas3::{gemmt_lower_into_with_frame, gemmt_workspace_bytes};
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[f64::NAN, f64::NAN, f64::NAN, f64::NAN], 2, 2)?;
/// let mut ws = Workspace::with_capacity_bytes(gemmt_workspace_bytes(2, 2, Par::Seq)?)?;
/// gemmt_lower_into_with_frame(0.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, ws.scope())?;
/// assert_eq!((c[(0, 0)], c[(1, 0)], c[(1, 1)]), (19.0, 43.0, 50.0));
/// assert!(c[(0, 1)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `c` is not square or `a`/`b` dimensions are
/// incompatible with `c`, [`Error::InvalidInput`] on logical factor size overflow,
/// [`Error::NonFiniteInput`] if `alpha`, `beta`, active `a`/`b` (when `alpha != 0.0 && k > 0`), or
/// the lower triangle of `c` (when `beta != 0.0`) contains `NaN`/`±Inf`,
/// [`Error::AllocationFailed`] if `frame` lacks required packing capacity, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or underflows a
/// mathematically nonzero value to `0.0`. All errors leave `c` untouched.
pub fn gemmt_lower_into_with_frame<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    run_gemmt_exec::<true>(beta, c, alpha, a, b, par, frame)
}

/// Compute the lower-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le j \le i < n$
/// using a reusable [`Workspace`].
///
/// Leaves the strict upper triangle ($i < j$) of `c` unread and bitwise untouched, overwrites the
/// lower triangle without reading when `beta == 0.0`, and performs strictly `0` heap allocations
/// once `ws` has been warmed up or pre-allocated to [`gemmt_workspace_bytes`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::gemmt_lower_into;
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[2.0, 1.0, 0.0, 3.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[1.0, 4.0, 2.0, 5.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[10.0, f64::NAN, 20.0, 30.0], 2, 2)?;
/// let mut ws = Workspace::new();
/// gemmt_lower_into(1.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, &mut ws)?;
/// assert_eq!((c[(0, 0)], c[(1, 0)], c[(1, 1)]), (14.0, 26.0, 45.0));
/// assert!(c[(0, 1)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Checks the same dimension, finiteness, range, and workspace-allocation conditions as
/// [`gemmt_lower_into_with_frame`], leaving `c` untouched on error.
pub fn gemmt_lower_into<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into().run(|par| {
        let n = validate_gemmt_shapes(c.as_ref(), a, b)?;
        let need = if alpha != 0.0 && a.ncols() != 0 {
            gemmt_workspace_bytes_par(n, a.ncols(), par)?
        } else {
            0
        };
        let frame = ws.try_scope(need)?;
        run_gemmt_exec::<true>(beta, c, alpha, a, b, par, frame)
    })
}

/// Compute the upper-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le i \le j < n$
/// using a caller-provided [`WorkspaceFrame`].
///
/// Exploits ~50% FLOP reduction relative to full [`super::gemm_into_with_frame`] via panel-blocked
/// triangular partitioning (`PANEL_NB = 48`, `LEAF_NB = 24`). Entries in the strict lower triangle ($i > j$) of `c`
/// are never read or written (even if populated with `NaN` or `±Inf`), and when `beta == 0.0`
/// pre-existing entries in the upper triangle of `c` are overwritten without reading. Reserve
/// [`gemmt_workspace_bytes`] bytes for `frame` to guarantee strictly `0` heap allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas3::{gemmt_upper_into_with_frame, gemmt_workspace_bytes};
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[f64::NAN, f64::NAN, f64::NAN, f64::NAN], 2, 2)?;
/// let mut ws = Workspace::with_capacity_bytes(gemmt_workspace_bytes(2, 2, Par::Seq)?)?;
/// gemmt_upper_into_with_frame(0.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, ws.scope())?;
/// assert_eq!((c[(0, 0)], c[(0, 1)], c[(1, 1)]), (19.0, 22.0, 50.0));
/// assert!(c[(1, 0)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `c` is not square or `a`/`b` dimensions are
/// incompatible with `c`, [`Error::InvalidInput`] on logical factor size overflow,
/// [`Error::NonFiniteInput`] if `alpha`, `beta`, active `a`/`b` (when `alpha != 0.0 && k > 0`), or
/// the upper triangle of `c` (when `beta != 0.0`) contains `NaN`/`±Inf`,
/// [`Error::AllocationFailed`] if `frame` lacks required packing capacity, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or underflows a
/// mathematically nonzero value to `0.0`. All errors leave `c` untouched.
pub fn gemmt_upper_into_with_frame<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    run_gemmt_exec::<false>(beta, c, alpha, a, b, par, frame)
}

/// Compute the upper-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le i \le j < n$
/// using a reusable [`Workspace`].
///
/// Leaves the strict lower triangle ($i > j$) of `c` unread and bitwise untouched, overwrites the
/// upper triangle without reading when `beta == 0.0`, and performs strictly `0` heap allocations
/// once `ws` has been warmed up or pre-allocated to [`gemmt_workspace_bytes`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::gemmt_upper_into;
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[2.0, 1.0, 0.0, 3.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[1.0, 4.0, 2.0, 5.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[10.0, 20.0, f64::NAN, 30.0], 2, 2)?;
/// let mut ws = Workspace::new();
/// gemmt_upper_into(1.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, &mut ws)?;
/// assert_eq!((c[(0, 0)], c[(0, 1)], c[(1, 1)]), (14.0, 33.0, 45.0));
/// assert!(c[(1, 0)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Checks the same dimension, finiteness, range, and workspace-allocation conditions as
/// [`gemmt_upper_into_with_frame`], leaving `c` untouched on error.
pub fn gemmt_upper_into<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into().run(|par| {
        let n = validate_gemmt_shapes(c.as_ref(), a, b)?;
        let need = if alpha != 0.0 && a.ncols() != 0 {
            gemmt_workspace_bytes_par(n, a.ncols(), par)?
        } else {
            0
        };
        let frame = ws.try_scope(need)?;
        run_gemmt_exec::<false>(beta, c, alpha, a, b, par, frame)
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{
        gemmt_lower_into, gemmt_lower_into_with_frame, gemmt_upper_into,
        gemmt_upper_into_with_frame, gemmt_workspace_bytes,
    };
    use crate::blas3::gemm_into;

    #[test]
    fn gemmt_lower_and_upper_match_gemm_on_active_triangle_and_isolate_opposite_nan() {
        let mut ws = Workspace::new();
        let sizes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 0), (1, 1), (7, 5), (8, 9), (9, 7), (21, 19)]
        } else {
            &[
                (0, 0),
                (1, 1),
                (3, 5),
                (15, 17),
                (16, 16),
                (17, 23),
                (33, 29),
                (65, 67),
                (129, 65),
            ]
        };
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x1234);

        for &(n, k) in sizes {
            let a_cm = Mat::from_fn(n, k, |i, p| {
                ((i * 7 + p * 11 + 3) % 29) as f64 * 0.125 - 1.5
            });
            let b_cm = Mat::from_fn(k, n, |p, j| {
                ((p * 5 + j * 13 + 1) % 31) as f64 * 0.125 - 1.75
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();

            let c_init = Mat::from_fn(n, n, |i, j| ((i * 3 + j * 5 + 2) % 17) as f64 * 0.25 - 2.0);
            let mut full = c_init.clone();
            gemm_into(
                -0.5,
                full.as_mut(),
                1.25,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            for (a_view, b_view, row_out) in [
                (a_cm.as_ref(), b_cm.as_ref(), false),
                (a_rm.as_ref(), b_cm.as_ref(), true),
                (a_cm.as_ref(), b_rm.as_ref(), false),
            ] {
                let mut c_lo = if row_out {
                    c_init.to_row_major()
                } else {
                    c_init.clone()
                };
                let mut c_up = if row_out {
                    c_init.to_row_major()
                } else {
                    c_init.clone()
                };
                for j in 0..n {
                    for i in 0..j {
                        c_lo[(i, j)] = sentinel;
                    }
                    for i in (j + 1)..n {
                        c_up[(i, j)] = sentinel;
                    }
                }

                gemmt_lower_into(-0.5, c_lo.as_mut(), 1.25, a_view, b_view, Par::Seq, &mut ws)
                    .unwrap();
                gemmt_upper_into(-0.5, c_up.as_mut(), 1.25, a_view, b_view, Par::Seq, &mut ws)
                    .unwrap();

                for j in 0..n {
                    for i in 0..n {
                        if i >= j {
                            assert!(
                                (c_lo[(i, j)] - full[(i, j)]).abs() <= 1e-12,
                                "lower mismatch at ({i}, {j}) for n={n}, k={k}"
                            );
                        } else {
                            assert_eq!(c_lo[(i, j)].to_bits(), sentinel.to_bits());
                        }
                        if i <= j {
                            assert!(
                                (c_up[(i, j)] - full[(i, j)]).abs() <= 1e-12,
                                "upper mismatch at ({i}, {j}) for n={n}, k={k}"
                            );
                        } else {
                            assert_eq!(c_up[(i, j)].to_bits(), sentinel.to_bits());
                        }
                    }
                }
            }

            // `beta == 0.0` ignores pre-existing NaNs in the active triangle while preserving opposite NaNs.
            let mut dirty_lo = Mat::from_fn(n, n, |_, _| sentinel);
            let mut dirty_up = Mat::from_fn_row_major(n, n, |_, _| sentinel);
            let mut full_zero = Mat::zeros(n, n);
            gemm_into(
                0.0,
                full_zero.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let bytes = gemmt_workspace_bytes(n, k, Par::Seq).unwrap();
            let mut frame_ws = Workspace::with_capacity_bytes(bytes).unwrap();
            gemmt_lower_into_with_frame(
                0.0,
                dirty_lo.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                frame_ws.scope(),
            )
            .unwrap();
            gemmt_upper_into_with_frame(
                0.0,
                dirty_up.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                frame_ws.scope(),
            )
            .unwrap();
            for j in 0..n {
                for i in 0..n {
                    if i >= j {
                        assert!((dirty_lo[(i, j)] - full_zero[(i, j)]).abs() <= 1e-12);
                    } else {
                        assert_eq!(dirty_lo[(i, j)].to_bits(), sentinel.to_bits());
                    }
                    if i <= j {
                        assert!((dirty_up[(i, j)] - full_zero[(i, j)]).abs() <= 1e-12);
                    } else {
                        assert_eq!(dirty_up[(i, j)].to_bits(), sentinel.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn gemmt_thread_determinism_and_frame_preflight_atomicity() {
        let (n, k) = if cfg!(miri) { (21, 19) } else { (145, 73) };
        let a = Mat::from_fn(n, k, |i, p| {
            ((i * 11 + p * 3 + 1) % 37) as f64 * 0.0625 - 1.0
        });
        let b = Mat::from_fn(k, n, |p, j| {
            ((p * 7 + j * 5 + 2) % 41) as f64 * 0.0625 - 1.25
        });
        let c0 = Mat::from_fn(n, n, |i, j| ((i + j * 3) % 19) as f64 * 0.125 - 0.75);

        let mut lo_seq = c0.clone();
        let mut up_seq = c0.to_row_major();
        let mut ws = Workspace::new();
        gemmt_lower_into(
            0.5,
            lo_seq.as_mut(),
            -0.75,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        gemmt_upper_into(
            0.5,
            up_seq.as_mut(),
            -0.75,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();

        for par in [Par::Threads(2), Par::Threads(4), Par::Auto] {
            let bytes = gemmt_workspace_bytes(n, k, par).unwrap();
            let mut fws = Workspace::with_capacity_bytes(bytes).unwrap();
            let mut lo_par = c0.clone();
            let mut up_par = c0.to_row_major();
            gemmt_lower_into_with_frame(
                0.5,
                lo_par.as_mut(),
                -0.75,
                a.as_ref(),
                b.as_ref(),
                par,
                fws.scope(),
            )
            .unwrap();
            gemmt_upper_into_with_frame(
                0.5,
                up_par.as_mut(),
                -0.75,
                a.as_ref(),
                b.as_ref(),
                par,
                fws.scope(),
            )
            .unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(lo_par[(i, j)].to_bits(), lo_seq[(i, j)].to_bits());
                    assert_eq!(up_par[(i, j)].to_bits(), up_seq[(i, j)].to_bits());
                }
            }
        }

        // Strided operands exceeding small-GEMM stack bounds (`PANEL_NB > 16` on AVX2, or any size
        // on scalar builds) must fail closed on an empty frame without mutating `C`.
        if super::PANEL_NB > 16 || !crate::simd::has_avx2_fma() {
            let (np, kp) = if cfg!(miri) { (49, 17) } else { (n, k) };
            let mut pad_a = vec![1.0_f64; (2 * np + 1) * (2 * kp + 1)];
            pad_a[0] = 2.0;
            let a_strided = MatRef::from_strided_slice(&pad_a, np, kp, 2, 2 * np + 1).unwrap();
            let b_pack = Mat::from_fn(kp, np, |p, j| ((p + j) % 7) as f64 * 0.25);
            let c_pack0 = Mat::from_fn(np, np, |i, j| (i + j) as f64 + 1.0);
            let mut c_untouched = c_pack0.clone();
            let mut empty_ws = Workspace::new();
            assert!(matches!(
                gemmt_lower_into_with_frame(
                    1.0,
                    c_untouched.as_mut(),
                    1.0,
                    a_strided,
                    b_pack.as_ref(),
                    Par::Seq,
                    empty_ws.scope(),
                ),
                Err(Error::AllocationFailed { .. })
            ));
            assert_eq!(c_untouched, c_pack0);
        }
    }

    #[test]
    fn gemmt_fail_closed_validation_and_exact_overflow_recovery() {
        let mut ws = Workspace::new();
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 99);
        let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let b = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2).unwrap();
        let mut c = Mat::from_row_major_slice(&[1.0, sentinel, 2.0, 3.0], 2, 2).unwrap();
        let c_ref = c.as_ref();
        let before_bits: Vec<u64> = (0..2)
            .flat_map(|j| (0..2).map(move |i| c_ref[(i, j)].to_bits()))
            .collect();

        // Dimension mismatches
        let rect_c = Mat::zeros(2, 3);
        let mut rect_c = rect_c;
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                rect_c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            gemmt_upper_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref().subrows(0, 1).unwrap(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref().subcols(0, 1).unwrap(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));

        // Broadcast size overflow
        let huge = MatRef::from_strided_slice(&[1.0], 2, usize::MAX, 0, 0).unwrap();
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                c.as_mut(),
                0.0,
                huge,
                huge.transpose(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::InvalidInput { .. })
        ));

        // Canonical column-major NonFiniteInput index on `a`, `b`, and active triangle of `c`
        let mut bad_a = a.to_row_major();
        bad_a[(1, 0)] = f64::NAN; // col-major index = 0 * 2 + 1 = 1
        assert_eq!(
            gemmt_upper_into(
                0.0,
                c.as_mut(),
                1.0,
                bad_a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        let mut bad_b = b.to_row_major();
        bad_b[(0, 1)] = f64::INFINITY; // col-major index = 1 * 2 + 0 = 2
        assert_eq!(
            gemmt_upper_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                bad_b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "b".to_owned(),
                index: 2,
            })
        );
        // `c[(0, 1)]` is `sentinel` (NaN): ignored by `gemmt_lower_into`, rejected at index 2 by `gemmt_upper_into` when `beta != 0`!
        assert_eq!(
            gemmt_upper_into(
                1.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "c".to_owned(),
                index: 2,
            })
        );
        let c_ref = c.as_ref();
        let after_bits: Vec<u64> = (0..2)
            .flat_map(|j| (0..2).map(move |i| c_ref[(i, j)].to_bits()))
            .collect();
        assert_eq!(after_bits, before_bits);

        // `alpha == 0.0` ignores poisoned `a` and `b`, scaling only the active triangle.
        gemmt_lower_into(
            2.0,
            c.as_mut(),
            0.0,
            bad_a.as_ref(),
            bad_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!((c[(0, 0)], c[(1, 0)], c[(1, 1)]), (2.0, 4.0, 6.0));
        assert_eq!(c[(0, 1)].to_bits(), sentinel.to_bits());

        // Exact super-MAX cancellation recovery & atomic overflow rejection
        let u = f64::from_bits(1);
        let a_ext =
            Mat::from_row_major_slice(&[f64::MAX, u, -f64::MAX, 0.0, 1.0, 0.0], 2, 3).unwrap();
        let b_ext = Mat::from_row_major_slice(&[2.0, 0.0, 1.0, 1.0, 2.0, 0.0], 3, 2).unwrap();
        let mut c_ext = Mat::from_row_major_slice(&[0.0, sentinel, 0.0, 0.0], 2, 2).unwrap();
        gemmt_lower_into(
            0.0,
            c_ext.as_mut(),
            1.0,
            a_ext.as_ref(),
            b_ext.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(c_ext[(0, 0)].to_bits(), u.to_bits());
        assert_eq!(c_ext[(1, 0)], 1.0);
        assert_eq!(c_ext[(1, 1)], 1.0);
        assert_eq!(c_ext[(0, 1)].to_bits(), sentinel.to_bits());

        // Late-entry overflow in `(1, 1)` leaves `(0, 0)` untouched!
        let a_ovf = Mat::from_row_major_slice(&[1.0, f64::MAX], 2, 1).unwrap();
        let b_ovf = Mat::from_row_major_slice(&[1.0, 2.0], 1, 2).unwrap();
        let saved_ext = c_ext.clone();
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                c_ext.as_mut(),
                1.0,
                a_ovf.as_ref(),
                b_ovf.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(c_ext[(0, 0)].to_bits(), saved_ext[(0, 0)].to_bits());
        assert_eq!(c_ext[(0, 1)].to_bits(), sentinel.to_bits());
    }
}
