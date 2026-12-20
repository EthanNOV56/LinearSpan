//! Blocked Level-3 BLAS triangular matrix-matrix products (`trmm_*`) for lower-triangular
//! factors with dense or lower-triangular operands:
//!
//! - Left lower product: $C \leftarrow L Z$ ([`trmm_lower_left_into`]) and in-place
//!   $Z \leftarrow L Z$ ([`trmm_lower_left_in_place`]).
//! - Right transposed lower product: $C \leftarrow Z L^\top$ ([`trmm_lower_t_right_into`]) and
//!   in-place $Z \leftarrow Z L^\top$ ([`trmm_lower_t_right_in_place`]).
//! - Lower-by-lower product: $C \leftarrow L_1 L_2$ ([`trmm_lower_lower_into`]) and in-place
//!   $L_2 \leftarrow L_1 L_2$ ([`trmm_lower_lower_in_place`]), exploiting both lower triangles
//!   and zeroing the strict upper triangle of the destination.
//!
//! All routines strictly ignore the strict upper triangle ($i < j$) of every lower-triangular
//! factor, validate dimensions and accessed finite entries before mutating the destination, fall
//! back to exact triple-product accumulation without mutating the destination on range errors,
//! support arbitrary borrowed strided views ([`MatRef`] / [`MatMut`]), and perform strictly `0`
//! heap allocations when [`Workspace`] is pre-sized via [`trmm_workspace_bytes`] or warmed up.

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    exact::sum_triple_products, validate_square_mat,
};

use crate::blas1::with_fma;
use crate::products::{ordinary, ordinary_matrix};
use crate::simd::gemm_dispatch_with_frame;

use super::{check_factor_size, gemm_workspace_bytes};

/// Diagonal triangular block size (`16`), an exact multiple of AVX2 `MR = 8` and scalar `4 × 4`
/// register tiles so off-diagonal panels hit zero-remainder SIMD tiles while diagonal `16 × 16`
/// blocks (`2 KiB`) stay in L1d and skip all strict-upper `4 × 4` sub-tiles.
const TRMM_NB: usize = 16;

/// Number of 4-lane vector strips in [`TRMM_NB`].
const NB_STRIPS: usize = TRMM_NB / 4;

/// Maximum cross-dimension chunked into an in-place panel staging tile (`16 × 1024 × 8 = 128 KiB`),
/// bounding scratch memory on very wide or tall operands while spanning a full BLIS panel.
#[cfg(not(miri))]
const TRMM_PANEL_SPAN: usize = 1024;
#[cfg(miri)]
const TRMM_PANEL_SPAN: usize = 32;

/// Stack staging capacity in `f64` elements (`16 × 64 = 8 KiB` in release/test, `2 KiB` under
/// Miri) so small and medium in-place calls (`n <= 64`) require zero [`Workspace`] bytes.
#[cfg(not(miri))]
const STACK_TILE_ELEMS: usize = TRMM_NB * 64;
#[cfg(miri)]
const STACK_TILE_ELEMS: usize = TRMM_NB * 16;

#[inline(always)]
fn slice_all_ordinary(s: &[f64]) -> bool {
    let (chunks, tail) = s.as_chunks::<4>();
    let mut ok = true;
    for c in chunks {
        ok &= ordinary(c[0]) & ordinary(c[1]) & ordinary(c[2]) & ordinary(c[3]);
    }
    for &v in tail {
        ok &= ordinary(v);
    }
    ok
}

/// Single-pass branchless `with_fma` range scan over the active lower triangle ($i \ge j$) of `a`.
#[inline]
fn fast_ordinary_lower(a: MatRef<'_, f64>) -> bool {
    let n = a.nrows();
    if let Some((data, cs)) = a.try_strided_col_major() {
        return with_fma(
            #[inline(always)]
            || {
                (0..n).fold(true, |ok, j| {
                    ok & slice_all_ordinary(&data[j * cs + j..j * cs + n])
                })
            },
        );
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        return with_fma(
            #[inline(always)]
            || {
                (0..n).fold(true, |ok, i| {
                    ok & slice_all_ordinary(&data[i * rs..i * rs + i + 1])
                })
            },
        );
    }
    false
}

/// Single-pass branchless `with_fma` range scan over all logical entries of `a`.
#[inline]
fn fast_ordinary_dense(a: MatRef<'_, f64>) -> bool {
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return with_fma(
            #[inline(always)]
            || slice_all_ordinary(flat),
        );
    }
    let (m, n) = a.shape();
    if let Some((data, cs)) = a.try_strided_col_major() {
        return with_fma(
            #[inline(always)]
            || {
                (0..n).fold(true, |ok, j| {
                    ok & slice_all_ordinary(&data[j * cs..j * cs + m])
                })
            },
        );
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        return with_fma(
            #[inline(always)]
            || {
                (0..m).fold(true, |ok, i| {
                    ok & slice_all_ordinary(&data[i * rs..i * rs + n])
                })
            },
        );
    }
    false
}

#[inline]
fn check_ordinary_lower(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if a.is_empty() || fast_ordinary_lower(a) {
        return Ok(true);
    }
    ordinary_matrix(name, a, true)
}

#[inline]
fn check_ordinary_dense(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if a.is_empty() || fast_ordinary_dense(a) {
        return Ok(true);
    }
    ordinary_matrix(name, a, false)
}

#[inline]
fn same_view(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> bool {
    let sa = a.as_storage_slice();
    let sb = b.as_storage_slice();
    sa.len() == sb.len()
        && core::ptr::eq(sa.as_ptr(), sb.as_ptr())
        && a.shape() == b.shape()
        && a.row_stride() == b.row_stride()
        && a.col_stride() == b.col_stride()
}

#[inline]
fn check_dim(context: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::DimensionMismatch {
            context: context.to_owned(),
            expected,
            actual,
        })
    }
}

#[inline]
fn add_workspace_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&sum| sum <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

#[inline]
fn staging_tile_bytes(tile_elems: usize) -> Result<usize> {
    if tile_elems <= STACK_TILE_ELEMS {
        Ok(0)
    } else {
        Workspace::bytes_for::<f64>(tile_elems)
    }
}

#[inline]
fn left_gemm_bytes(m: usize, n: usize, par: Par) -> Result<usize> {
    if m <= TRMM_NB || n == 0 {
        return Ok(0);
    }
    let n_eff = n.min(TRMM_PANEL_SPAN);
    let k_max = m - 1;
    let col_major = gemm_workspace_bytes(TRMM_NB, n_eff, k_max, par)?;
    let row_major = gemm_workspace_bytes(n_eff, TRMM_NB, k_max, par)?;
    Ok(col_major.max(row_major))
}

#[inline]
fn left_in_place_bytes(m: usize, n: usize, par: Par) -> Result<usize> {
    if m <= TRMM_NB || n == 0 {
        return Ok(0);
    }
    let panel_cols = n.min(TRMM_PANEL_SPAN);
    add_workspace_bytes(
        staging_tile_bytes(TRMM_NB * panel_cols)?,
        left_gemm_bytes(m, panel_cols, par)?,
    )
}

#[inline]
fn trmm_workspace_bytes_par(m: usize, n: usize, par: Par) -> Result<usize> {
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let left = left_gemm_bytes(m, n, par)?.max(left_in_place_bytes(m, n, par)?);
    let right = left_gemm_bytes(n, m, par)?.max(left_in_place_bytes(n, m, par)?);
    Ok(left.max(right))
}

#[inline]
fn tile_mat_mut(
    buf: &mut [f64],
    rows: usize,
    cols: usize,
    row_major: bool,
) -> Result<MatMut<'_, f64>> {
    if row_major {
        MatMut::from_row_major_slice_mut(buf, rows, cols)
    } else {
        MatMut::from_col_major_slice_mut(buf, rows, cols)
    }
}

/// Dispatch `C <- beta * C + alpha * A * B` within `frame`, automatically using the zero-copy
/// transpose identity $C^\top \leftarrow \beta C^\top + \alpha B^\top A^\top$ when `c` is
/// row-major so column-major SIMD and scalar microkernels stream unit-strided output columns.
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

#[inline(always)]
fn fma4_col(acc: &mut [f64; 4], lv: [f64; 4], b: f64) {
    for (a, &l) in acc.iter_mut().zip(lv.iter()) {
        *a = l.mul_add(b, *a);
    }
}

#[inline(always)]
fn fma8_axpy(acc: &mut [f64; 8], scale: f64, vec: &[f64; 8]) {
    for (a, &v) in acc.iter_mut().zip(vec.iter()) {
        *a = scale.mul_add(v, *a);
    }
}

/// Pack ONLY the lower triangle ($r \ge p$) of an `m × m` (`m <= TRMM_NB`) matrix `l` into 4-row
/// strips `l_packed[rs][p] = [L[4*rs, p], ..., L[4*rs+3, p]]` (zero-padded where `r < p` or
/// `r >= m`), strictly ignoring the strict upper triangle of `l`.
#[inline(always)]
fn pack_lower_left_strips(l: MatRef<'_, f64>) -> [[[f64; 4]; TRMM_NB]; NB_STRIPS] {
    let m = l.nrows();
    let row_strips = m.div_ceil(4);
    let mut packed = [[[0.0_f64; 4]; TRMM_NB]; NB_STRIPS];
    for (rs, strip) in packed[..row_strips].iter_mut().enumerate() {
        let r_base = rs * 4;
        let r_rem = (m - r_base).min(4);
        let p_end = r_base + r_rem;
        for (p, slot) in strip[..p_end].iter_mut().enumerate() {
            for (lane, dst) in slot[..r_rem].iter_mut().enumerate() {
                let r = r_base + lane;
                if r >= p {
                    *dst = l[(r, p)];
                }
            }
        }
    }
    packed
}

/// Pack ONLY the lower triangle ($p \ge j$) of a `k × k` (`k <= TRMM_NB`) matrix `l` into 4-column
/// strips `l_packed[cs][p] = [L[p, 4*cs], ..., L[p, 4*cs+3]]` (zero-padded where `p < j` or
/// `j >= k`), strictly ignoring the strict upper triangle of `l`.
#[inline(always)]
fn pack_lower_right_strips(l: MatRef<'_, f64>) -> [[[f64; 4]; TRMM_NB]; NB_STRIPS] {
    let k = l.nrows();
    let col_strips = k.div_ceil(4);
    let mut packed = [[[0.0_f64; 4]; TRMM_NB]; NB_STRIPS];
    for (cs, strip) in packed[..col_strips].iter_mut().enumerate() {
        let j_base = cs * 4;
        let j_rem = (k - j_base).min(4);
        for (off, slot) in strip[j_base..k].iter_mut().enumerate() {
            let p = j_base + off;
            for (lane, dst) in slot[..j_rem].iter_mut().enumerate() {
                let j = j_base + lane;
                if p >= j {
                    *dst = l[(p, j)];
                }
            }
        }
    }
    packed
}

#[inline(always)]
fn eval_left_cols_small<const W: usize>(
    accumulate: bool,
    m: usize,
    l_packed: &[[[f64; 4]; TRMM_NB]; NB_STRIPS],
    z_cols: [&[f64]; W],
    mut cols: [&mut [f64]; W],
) {
    let row_strips = m.div_ceil(4);
    for (rs, strip) in l_packed[..row_strips].iter().enumerate() {
        let r_base = rs * 4;
        let r_rem = (m - r_base).min(4);
        let p_end = r_base + r_rem;
        let mut acc = [[0.0_f64; 4]; W];
        if accumulate {
            for (a, col) in acc.iter_mut().zip(cols.iter()) {
                a[..r_rem].copy_from_slice(&col[r_base..r_base + r_rem]);
            }
        }
        for (p, &lv) in strip[..p_end].iter().enumerate() {
            for (a, zc) in acc.iter_mut().zip(z_cols.iter()) {
                fma4_col(a, lv, zc[p]);
            }
        }
        for (col, a) in cols.iter_mut().zip(acc.iter()) {
            col[r_base..r_base + r_rem].copy_from_slice(&a[..r_rem]);
        }
    }
}

#[inline(always)]
fn axpy_strips_8wide<const R: usize>(
    accumulate: bool,
    mut dst: [&mut [f64]; R],
    depth: usize,
    coeff_at: impl Fn(usize) -> [f64; R],
    src_data: &[f64],
    src_stride: usize,
    p_start: usize,
) {
    let len = dst[0].len();
    let mut c0 = 0_usize;
    while c0 + 8 <= len {
        let mut acc = [[0.0_f64; 8]; R];
        if accumulate {
            for (a, d) in acc.iter_mut().zip(dst.iter()) {
                a.copy_from_slice(&d[c0..c0 + 8]);
            }
        }
        for off in 0..depth {
            let lv = coeff_at(off);
            if let Some(sp) = src_data[(p_start + off) * src_stride + c0..].first_chunk::<8>() {
                for (a, &s) in acc.iter_mut().zip(lv.iter()) {
                    fma8_axpy(a, s, sp);
                }
            }
        }
        for (d, a) in dst.iter_mut().zip(acc.iter()) {
            d[c0..c0 + 8].copy_from_slice(a);
        }
        c0 += 8;
    }
    if c0 < len {
        let rem = len - c0;
        let mut acc = [[0.0_f64; 8]; R];
        if accumulate {
            for (a, d) in acc.iter_mut().zip(dst.iter()) {
                a[..rem].copy_from_slice(&d[c0..len]);
            }
        }
        let mut sp_pad = [0.0_f64; 8];
        for off in 0..depth {
            let base = (p_start + off) * src_stride;
            sp_pad[..rem].copy_from_slice(&src_data[base + c0..base + len]);
            let lv = coeff_at(off);
            for (a, &s) in acc.iter_mut().zip(lv.iter()) {
                fma8_axpy(a, s, &sp_pad);
            }
        }
        for (d, a) in dst.iter_mut().zip(acc.iter()) {
            d[c0..len].copy_from_slice(&a[..rem]);
        }
    }
}

/// Unblocked left lower-triangular product (`out <- (accumulate ? out : 0) + L * Z`), strictly
/// ignoring the strict upper triangle ($i < j$) of `l`.
fn trmm_lower_left_unblocked_acc(
    accumulate: bool,
    mut out: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
) {
    let (m, n) = out.shape();
    if m == 0 || n == 0 {
        return;
    }

    with_fma(
        #[inline(always)]
        || {
            if m <= TRMM_NB {
                if out.is_col_major()
                    && let Some((z_data, z_cs)) = z.try_strided_col_major()
                {
                    let l_packed = pack_lower_left_strips(l);
                    let mut j0 = 0_usize;
                    while let Some(cols) = out.col_slices_4_mut(0, j0, m) {
                        let z_cols = [
                            &z_data[j0 * z_cs..j0 * z_cs + m],
                            &z_data[(j0 + 1) * z_cs..(j0 + 1) * z_cs + m],
                            &z_data[(j0 + 2) * z_cs..(j0 + 2) * z_cs + m],
                            &z_data[(j0 + 3) * z_cs..(j0 + 3) * z_cs + m],
                        ];
                        eval_left_cols_small(accumulate, m, &l_packed, z_cols, cols);
                        j0 += 4;
                    }
                    for j in j0..n {
                        if let Some(col) = out.col_slice_mut(0, j, m) {
                            let zc = &z_data[j * z_cs..j * z_cs + m];
                            eval_left_cols_small(accumulate, m, &l_packed, [zc], [col]);
                        }
                    }
                    return;
                }

                if out.is_row_major()
                    && let Some((z_data, z_rs)) = z.try_strided_row_major()
                {
                    let l_packed = pack_lower_left_strips(l);
                    let full_strips = m / 4;
                    for (rs, strip) in l_packed[..full_strips].iter().enumerate() {
                        let r_base = rs * 4;
                        if let Some(rows) = out.row_slices_4_mut(r_base, 0, n) {
                            axpy_strips_8wide(
                                accumulate,
                                rows,
                                r_base + 4,
                                |p| strip[p],
                                z_data,
                                z_rs,
                                0,
                            );
                        }
                    }
                    for i in (full_strips * 4)..m {
                        let rs = i / 4;
                        let lane = i % 4;
                        let p_end = (rs * 4 + 4).min(m);
                        if let Some(row_dst) = out.row_slice_mut(i, 0, n) {
                            axpy_strips_8wide(
                                accumulate,
                                [row_dst],
                                p_end,
                                |p| [l_packed[rs][p][lane]],
                                z_data,
                                z_rs,
                                0,
                            );
                        }
                    }
                    return;
                }
            }

            for j in 0..n {
                for i in 0..m {
                    let mut sum = if accumulate { out[(i, j)] } else { 0.0 };
                    for p in 0..=i {
                        sum = l[(i, p)].mul_add(z[(p, j)], sum);
                    }
                    out[(i, j)] = sum;
                }
            }
        },
    );
}

/// Unblocked in-place left lower-triangular product $Z \leftarrow L Z$, staging `<= TRMM_NB`
/// strips on the stack (or traversing rows bottom-to-top) and ignoring the strict upper of `l`.
fn trmm_lower_left_unblocked_in_place(l: MatRef<'_, f64>, mut z: MatMut<'_, f64>) {
    let (m, n) = z.shape();
    if m == 0 || n == 0 {
        return;
    }

    with_fma(
        #[inline(always)]
        || {
            if m <= TRMM_NB {
                if z.is_col_major() {
                    let l_packed = pack_lower_left_strips(l);
                    let mut j0 = 0_usize;
                    let mut orig4 = [[0.0_f64; TRMM_NB]; 4];
                    while let Some(mut cols) = z.col_slices_4_mut(0, j0, m) {
                        for (buf, col) in orig4.iter_mut().zip(cols.iter_mut()) {
                            buf[..m].copy_from_slice(col);
                        }
                        let z_cols = [
                            &orig4[0][..m],
                            &orig4[1][..m],
                            &orig4[2][..m],
                            &orig4[3][..m],
                        ];
                        eval_left_cols_small(false, m, &l_packed, z_cols, cols);
                        j0 += 4;
                    }
                    let mut orig1 = [0.0_f64; TRMM_NB];
                    for j in j0..n {
                        if let Some(col) = z.col_slice_mut(0, j, m) {
                            orig1[..m].copy_from_slice(col);
                            eval_left_cols_small(false, m, &l_packed, [&orig1[..m]], [col]);
                        }
                    }
                    return;
                }

                if z.is_row_major() {
                    let l_packed = pack_lower_left_strips(l);
                    let full_strips = m / 4;
                    let mut orig = [0.0_f64; TRMM_NB * 8];
                    for c0 in (0..n).step_by(8) {
                        let cb = (n - c0).min(8);
                        for i in 0..m {
                            let row_buf = &mut orig[i * 8..(i + 1) * 8];
                            if let Some(src) = z.row_slice_mut(i, c0, cb) {
                                row_buf[..cb].copy_from_slice(src);
                            }
                            if cb < 8 {
                                row_buf[cb..].fill(0.0);
                            }
                        }
                        for (rs, strip) in l_packed[..full_strips].iter().enumerate() {
                            let r_base = rs * 4;
                            if let Some(rows) = z.row_slices_4_mut(r_base, c0, cb) {
                                axpy_strips_8wide(
                                    false,
                                    rows,
                                    r_base + 4,
                                    |p| strip[p],
                                    &orig,
                                    8,
                                    0,
                                );
                            }
                        }
                        for i in (full_strips * 4)..m {
                            let rs = i / 4;
                            let lane = i % 4;
                            let p_end = (rs * 4 + 4).min(m);
                            if let Some(row_dst) = z.row_slice_mut(i, c0, cb) {
                                axpy_strips_8wide(
                                    false,
                                    [row_dst],
                                    p_end,
                                    |p| [l_packed[rs][p][lane]],
                                    &orig,
                                    8,
                                    0,
                                );
                            }
                        }
                    }
                    return;
                }
            }

            for j in 0..n {
                for i in (0..m).rev() {
                    let mut sum = 0.0_f64;
                    for p in 0..=i {
                        sum = l[(i, p)].mul_add(z[(p, j)], sum);
                    }
                    z[(i, j)] = sum;
                }
            }
        },
    );
}

/// Unblocked right lower-triangular product (`out <- (accumulate ? out : 0) + A * L`, where `A`
/// is `m × k` dense and `L` is `k × k` lower triangular), strictly ignoring `p < j` of `l`.
fn trmm_lower_right_unblocked_acc(
    accumulate: bool,
    mut out: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    l: MatRef<'_, f64>,
) {
    let (m, k) = out.shape();
    if m == 0 || k == 0 {
        return;
    }

    with_fma(
        #[inline(always)]
        || {
            if k <= TRMM_NB
                && out.is_col_major()
                && let Some((a_data, a_cs)) = a.try_strided_col_major()
            {
                let l_packed = pack_lower_right_strips(l);
                let full_strips = k / 4;
                for (cs, strip) in l_packed[..full_strips].iter().enumerate() {
                    let j_base = cs * 4;
                    if let Some(cols) = out.col_slices_4_mut(0, j_base, m) {
                        axpy_strips_8wide(
                            accumulate,
                            cols,
                            k - j_base,
                            |off| strip[j_base + off],
                            a_data,
                            a_cs,
                            j_base,
                        );
                    }
                }
                for j in (full_strips * 4)..k {
                    let cs = j / 4;
                    let j_base = cs * 4;
                    let lane = j % 4;
                    if let Some(col_dst) = out.col_slice_mut(0, j, m) {
                        axpy_strips_8wide(
                            accumulate,
                            [col_dst],
                            k - j_base,
                            |off| [l_packed[cs][j_base + off][lane]],
                            a_data,
                            a_cs,
                            j_base,
                        );
                    }
                }
                return;
            }

            if k <= TRMM_NB
                && out.is_row_major()
                && let Some((a_data, a_rs)) = a.try_strided_row_major()
            {
                let l_packed = pack_lower_right_strips(l);
                let col_strips = k.div_ceil(4);
                for i in 0..m {
                    let a_row = &a_data[i * a_rs..i * a_rs + k];
                    if let Some(out_row) = out.row_slice_mut(i, 0, k) {
                        for (cs, strip) in l_packed[..col_strips].iter().enumerate() {
                            let j_base = cs * 4;
                            let j_rem = (k - j_base).min(4);
                            let mut acc = [0.0_f64; 4];
                            if accumulate {
                                acc[..j_rem].copy_from_slice(&out_row[j_base..j_base + j_rem]);
                            }
                            for (off, &lv) in strip[j_base..k].iter().enumerate() {
                                fma4_col(&mut acc, lv, a_row[j_base + off]);
                            }
                            out_row[j_base..j_base + j_rem].copy_from_slice(&acc[..j_rem]);
                        }
                    }
                }
                return;
            }

            for j in 0..k {
                for i in 0..m {
                    let mut sum = if accumulate { out[(i, j)] } else { 0.0 };
                    for p in j..k {
                        sum = a[(i, p)].mul_add(l[(p, j)], sum);
                    }
                    out[(i, j)] = sum;
                }
            }
        },
    );
}

/// Core `4 × 4` YMM register-tiled `n × n` (`n <= TRMM_NB`) lower × lower product exploiting
/// BOTH triangles (`20` of `64` tiles at `n = 16`), reading strictly `i >= j` from `l1` and `l2`
/// and returning column-major `[col][row]` storage with `0.0` in the strict upper triangle.
#[inline(always)]
fn eval_lower_lower_small_cols(
    n: usize,
    l1: MatRef<'_, f64>,
    l2: MatRef<'_, f64>,
) -> [[f64; TRMM_NB]; TRMM_NB] {
    let l1_packed = pack_lower_left_strips(l1);
    let mut l2_cols = [[0.0_f64; TRMM_NB]; TRMM_NB];
    for (j, col) in l2_cols[..n].iter_mut().enumerate() {
        for (off, slot) in col[j..n].iter_mut().enumerate() {
            *slot = l2[(j + off, j)];
        }
    }

    let mut out_cols = [[0.0_f64; TRMM_NB]; TRMM_NB];
    let strips = n.div_ceil(4);
    let full_col_strips = n / 4;

    for cs in 0..full_col_strips {
        let j_base = cs * 4;
        if let Some(z_cols) = l2_cols[j_base..].first_chunk::<4>()
            && let Some(cols) = out_cols[j_base..].first_chunk_mut::<4>()
        {
            for (rs_off, strip) in l1_packed[cs..strips].iter().enumerate() {
                let r_base = (cs + rs_off) * 4;
                let r_rem = (n - r_base).min(4);
                let mut acc = [[0.0_f64; 4]; 4];
                for (off, &lv) in strip[j_base..r_base + r_rem].iter().enumerate() {
                    let p = j_base + off;
                    for (a, zc) in acc.iter_mut().zip(z_cols.iter()) {
                        fma4_col(a, lv, zc[p]);
                    }
                }
                for (col, a) in cols.iter_mut().zip(acc.iter()) {
                    col[r_base..r_base + r_rem].copy_from_slice(&a[..r_rem]);
                }
            }
            for (lane, col) in cols.iter_mut().enumerate().skip(1) {
                col[j_base..j_base + lane].fill(0.0);
            }
        }
    }

    for j in (full_col_strips * 4)..n {
        let cs = j / 4;
        let zc = l2_cols[j];
        let col = &mut out_cols[j];
        for (rs_off, strip) in l1_packed[cs..strips].iter().enumerate() {
            let r_base = (cs + rs_off) * 4;
            let r_rem = (n - r_base).min(4);
            let mut acc0 = [0.0_f64; 4];
            for (off, &lv) in strip[j..r_base + r_rem].iter().enumerate() {
                fma4_col(&mut acc0, lv, zc[j + off]);
            }
            col[r_base..r_base + r_rem].copy_from_slice(&acc0[..r_rem]);
        }
        col[cs * 4..j].fill(0.0);
    }

    out_cols
}

#[inline(always)]
fn store_small_square_cols(mut dst: MatMut<'_, f64>, n: usize, cols: &[[f64; TRMM_NB]; TRMM_NB]) {
    if dst.is_col_major() {
        for (j, src_col) in cols[..n].iter().enumerate() {
            if let Some(col_dst) = dst.col_slice_mut(0, j, n) {
                col_dst.copy_from_slice(&src_col[..n]);
            }
        }
        return;
    }
    for j in 0..n {
        for (i, &val) in cols[j][..n].iter().enumerate() {
            dst[(i, j)] = val;
        }
    }
}

/// Unblocked lower × lower product $C \leftarrow L_1 L_2$ (`n × n`), writing `0.0` to the strict
/// upper triangle ($i < j$) and ignoring the strict upper triangles of `l1` and `l2`.
fn trmm_lower_lower_unblocked_into(
    mut out: MatMut<'_, f64>,
    l1: MatRef<'_, f64>,
    l2: MatRef<'_, f64>,
) {
    let n = out.nrows();
    if n == 0 {
        return;
    }
    with_fma(
        #[inline(always)]
        || {
            if n <= TRMM_NB {
                let cols = eval_lower_lower_small_cols(n, l1, l2);
                store_small_square_cols(out, n, &cols);
                return;
            }
            for j in 0..n {
                for i in 0..j {
                    out[(i, j)] = 0.0;
                }
                for i in j..n {
                    let mut sum = 0.0_f64;
                    for p in j..=i {
                        sum = l1[(i, p)].mul_add(l2[(p, j)], sum);
                    }
                    out[(i, j)] = sum;
                }
            }
        },
    );
}

/// Unblocked in-place lower × lower product $L_2 \leftarrow L_1 L_2$ (`n <= TRMM_NB`).
#[inline]
fn trmm_lower_lower_unblocked_in_place(l1: MatRef<'_, f64>, l2: MatMut<'_, f64>) {
    let n = l2.nrows();
    if n == 0 {
        return;
    }
    with_fma(
        #[inline(always)]
        || {
            let cols = eval_lower_lower_small_cols(n, l1, l2.as_ref());
            store_small_square_cols(l2, n, &cols);
        },
    );
}

/// Internal blocked out-of-place left lower-triangular product $C \leftarrow L Z$ on validated
/// ordinary-range operands.
fn trmm_lower_left_into_impl(
    mut out: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, n) = out.shape();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m <= TRMM_NB {
        trmm_lower_left_unblocked_acc(false, out, l, z);
        return Ok(());
    }

    let num_blocks = m.div_ceil(TRMM_NB);
    for b in (0..num_blocks).rev() {
        let k0 = b * TRMM_NB;
        let kb = (m - k0).min(TRMM_NB);
        let l_diag = l.submatrix(k0, k0, kb, kb)?;
        let mut out_blk = out.reborrow_mut().subrows_mut(k0, kb)?;
        if k0 == 0 {
            let z_diag = z.subrows(0, kb)?;
            trmm_lower_left_unblocked_acc(false, out_blk, l_diag, z_diag);
        } else {
            let l_off = l.submatrix(k0, 0, kb, k0)?;
            for j0 in (0..n).step_by(TRMM_PANEL_SPAN) {
                let nb = (n - j0).min(TRMM_PANEL_SPAN);
                let z_top = z.submatrix(0, j0, k0, nb)?;
                let z_diag = z.submatrix(k0, j0, kb, nb)?;
                let mut out_panel = out_blk.reborrow_mut().subcols_mut(j0, nb)?;
                gemm_frame_auto_layout(
                    0.0,
                    out_panel.reborrow_mut(),
                    1.0,
                    l_off,
                    z_top,
                    par,
                    frame.reborrow(),
                )?;
                trmm_lower_left_unblocked_acc(true, out_panel, l_diag, z_diag);
            }
        }
    }
    Ok(())
}

/// Internal blocked in-place left lower-triangular product $Z \leftarrow L Z$ on validated
/// ordinary-range operands, traversing block-rows from bottom to top.
fn trmm_lower_left_in_place_impl(
    l: MatRef<'_, f64>,
    mut z: MatMut<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, n) = z.shape();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m <= TRMM_NB {
        trmm_lower_left_unblocked_in_place(l, z);
        return Ok(());
    }

    let use_row_major_tile = z.is_row_major();
    let panel_cols = n.min(TRMM_PANEL_SPAN);
    let max_tile_elems = TRMM_NB * panel_cols;
    let mut stack_tile = [0.0_f64; STACK_TILE_ELEMS];
    let (tile_storage, mut gemm_frame) = if max_tile_elems <= STACK_TILE_ELEMS {
        (&mut stack_tile[..max_tile_elems], frame)
    } else {
        frame.try_alloc::<f64>(max_tile_elems)?
    };

    let num_blocks = m.div_ceil(TRMM_NB);
    for b in (0..num_blocks).rev() {
        let k0 = b * TRMM_NB;
        let kb = (m - k0).min(TRMM_NB);
        let l_diag = l.submatrix(k0, k0, kb, kb)?;
        if k0 == 0 {
            let z_0 = z.reborrow_mut().subrows_mut(0, kb)?;
            trmm_lower_left_unblocked_in_place(l_diag, z_0);
        } else {
            let l_off = l.submatrix(k0, 0, kb, k0)?;
            for j0 in (0..n).step_by(TRMM_PANEL_SPAN) {
                let nb = (n - j0).min(TRMM_PANEL_SPAN);
                let mut tmp =
                    tile_mat_mut(&mut tile_storage[..kb * nb], kb, nb, use_row_major_tile)?;
                {
                    let z_ref = z.as_ref();
                    let z_top = z_ref.submatrix(0, j0, k0, nb)?;
                    let z_diag = z_ref.submatrix(k0, j0, kb, nb)?;
                    gemm_frame_auto_layout(
                        0.0,
                        tmp.reborrow_mut(),
                        1.0,
                        l_off,
                        z_top,
                        par,
                        gemm_frame.reborrow(),
                    )?;
                    trmm_lower_left_unblocked_acc(true, tmp.reborrow_mut(), l_diag, z_diag);
                }
                let mut dst = z.reborrow_mut().submatrix_mut(k0, j0, kb, nb)?;
                dst.copy_from(tmp.as_ref())?;
            }
        }
    }
    Ok(())
}

/// Accumulate $D \leftarrow D + A L$ where $A$ is `m × h` dense and $L$ is `h × h` lower
/// triangular, ignoring the strict upper triangle of $L$.
fn trmm_lower_right_add_into_impl(
    mut out: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    l: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, h) = out.shape();
    if m == 0 || h == 0 {
        return Ok(());
    }

    for j0 in (0..h).step_by(TRMM_NB) {
        let kb = (h - j0).min(TRMM_NB);
        let j1 = j0 + kb;
        let l_jj = l.submatrix(j0, j0, kb, kb)?;
        for r0 in (0..m).step_by(TRMM_PANEL_SPAN) {
            let rb = (m - r0).min(TRMM_PANEL_SPAN);
            let a_j = a.submatrix(r0, j0, rb, kb)?;
            let mut out_chunk = out.reborrow_mut().submatrix_mut(r0, j0, rb, kb)?;
            trmm_lower_right_unblocked_acc(true, out_chunk.reborrow_mut(), a_j, l_jj);
            if j1 < h {
                let a_right = a.submatrix(r0, j1, rb, h - j1)?;
                let l_below = l.submatrix(j1, j0, h - j1, kb)?;
                gemm_frame_auto_layout(
                    1.0,
                    out_chunk,
                    1.0,
                    a_right,
                    l_below,
                    par,
                    frame.reborrow(),
                )?;
            }
        }
    }
    Ok(())
}

/// Accumulate $L_{2,21} \leftarrow L_{2,21} + A \cdot L_{2,11}$ inside `l2` (`n × n`), where
/// `L_{2,11}` is `l2[0..h, 0..h]` (lower triangular) and `L_{2,21}` is `l2[h..n, 0..h]`,
/// matching [`trmm_lower_right_add_into_impl`] bit-for-bit without aliasing borrows.
fn trmm_lower_right_add_in_place_l2(
    l2: &mut MatMut<'_, f64>,
    h: usize,
    a: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = a.nrows();
    if m == 0 || h == 0 {
        return Ok(());
    }

    let use_row_major_tile = l2.is_row_major();
    let panel_rows = m.min(TRMM_PANEL_SPAN);
    let max_tile_elems = panel_rows * h.min(TRMM_NB);
    let mut stack_tile = [0.0_f64; STACK_TILE_ELEMS];
    let (tile_storage, mut gemm_frame) = if max_tile_elems <= STACK_TILE_ELEMS {
        (&mut stack_tile[..max_tile_elems], frame)
    } else {
        frame.try_alloc::<f64>(max_tile_elems)?
    };

    for j0 in (0..h).step_by(TRMM_NB) {
        let kb = (h - j0).min(TRMM_NB);
        let j1 = j0 + kb;
        for r0 in (0..m).step_by(TRMM_PANEL_SPAN) {
            let rb = (m - r0).min(TRMM_PANEL_SPAN);
            let mut tmp = tile_mat_mut(&mut tile_storage[..rb * kb], rb, kb, use_row_major_tile)?;
            {
                let l2_ref = l2.as_ref();
                let dst_prev = l2_ref.submatrix(h + r0, j0, rb, kb)?;
                tmp.copy_from(dst_prev)?;
                let a_j = a.submatrix(r0, j0, rb, kb)?;
                let l_jj = l2_ref.submatrix(j0, j0, kb, kb)?;
                trmm_lower_right_unblocked_acc(true, tmp.reborrow_mut(), a_j, l_jj);
                if j1 < h {
                    let a_right = a.submatrix(r0, j1, rb, h - j1)?;
                    let l_below = l2_ref.submatrix(j1, j0, h - j1, kb)?;
                    gemm_frame_auto_layout(
                        1.0,
                        tmp.reborrow_mut(),
                        1.0,
                        a_right,
                        l_below,
                        par,
                        gemm_frame.reborrow(),
                    )?;
                }
            }
            let mut dst = l2.reborrow_mut().submatrix_mut(h + r0, j0, rb, kb)?;
            dst.copy_from(tmp.as_ref())?;
        }
    }
    Ok(())
}

/// Recursive `2 × 2` blocked out-of-place lower × lower product $C \leftarrow L_1 L_2$
/// ($\approx n^3 / 6$ multiply-adds), zeroing the strict upper triangle of `out`.
fn trmm_lower_lower_into_impl(
    mut out: MatMut<'_, f64>,
    l1: MatRef<'_, f64>,
    l2: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = out.nrows();
    if n == 0 {
        return Ok(());
    }
    if n <= TRMM_NB {
        trmm_lower_lower_unblocked_into(out, l1, l2);
        return Ok(());
    }

    let h = (n.div_ceil(TRMM_NB) / 2) * TRMM_NB;
    let bot = n - h;

    // 1. Bottom-right lower × lower: C_22 <- L1_22 * L2_22
    trmm_lower_lower_into_impl(
        out.reborrow_mut().submatrix_mut(h, h, bot, bot)?,
        l1.submatrix(h, h, bot, bot)?,
        l2.submatrix(h, h, bot, bot)?,
        par,
        frame.reborrow(),
    )?;

    // 2. Strict upper quadrant: C_12 <- 0
    out.reborrow_mut().submatrix_mut(0, h, h, bot)?.fill(0.0);

    // 3. Bottom-left rectangular quadrant: C_21 <- L1_22 * L2_21 + L1_21 * L2_11
    trmm_lower_left_into_impl(
        out.reborrow_mut().submatrix_mut(h, 0, bot, h)?,
        l1.submatrix(h, h, bot, bot)?,
        l2.submatrix(h, 0, bot, h)?,
        par,
        frame.reborrow(),
    )?;
    trmm_lower_right_add_into_impl(
        out.reborrow_mut().submatrix_mut(h, 0, bot, h)?,
        l1.submatrix(h, 0, bot, h)?,
        l2.submatrix(0, 0, h, h)?,
        par,
        frame.reborrow(),
    )?;

    // 4. Top-left lower × lower: C_11 <- L1_11 * L2_11
    trmm_lower_lower_into_impl(
        out.submatrix_mut(0, 0, h, h)?,
        l1.submatrix(0, 0, h, h)?,
        l2.submatrix(0, 0, h, h)?,
        par,
        frame,
    )
}

/// Recursive `2 × 2` blocked in-place lower × lower product $L_2 \leftarrow L_1 L_2$
/// ($\approx n^3 / 6$ multiply-adds), zeroing the strict upper triangle of `l2` and ordered
/// bottom-right -> top-right -> bottom-left -> top-left so unread quadrants of `l2` remain intact.
fn trmm_lower_lower_in_place_impl(
    l1: MatRef<'_, f64>,
    mut l2: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = l2.nrows();
    if n == 0 {
        return Ok(());
    }
    if n <= TRMM_NB {
        trmm_lower_lower_unblocked_in_place(l1, l2);
        return Ok(());
    }

    let h = (n.div_ceil(TRMM_NB) / 2) * TRMM_NB;
    let bot = n - h;

    // 1. Bottom-right lower × lower: L2_22 <- L1_22 * L2_22 (leaves L2_21 and L2_11 untouched).
    trmm_lower_lower_in_place_impl(
        l1.submatrix(h, h, bot, bot)?,
        l2.reborrow_mut().submatrix_mut(h, h, bot, bot)?,
        par,
        frame.reborrow(),
    )?;

    // 2. Strict upper quadrant: L2_12 <- 0 without reading prior entries.
    l2.reborrow_mut().submatrix_mut(0, h, h, bot)?.fill(0.0);

    // 3. Bottom-left quadrant: L2_21 <- L1_22 * L2_21 + L1_21 * L2_11 (leaves L2_11 untouched).
    trmm_lower_left_in_place_impl(
        l1.submatrix(h, h, bot, bot)?,
        l2.reborrow_mut().submatrix_mut(h, 0, bot, h)?,
        par,
        frame.reborrow(),
    )?;
    trmm_lower_right_add_in_place_l2(
        &mut l2,
        h,
        l1.submatrix(h, 0, bot, h)?,
        par,
        frame.reborrow(),
    )?;

    // 4. Top-left lower × lower: L2_11 <- L1_11 * L2_11.
    trmm_lower_lower_in_place_impl(
        l1.submatrix(0, 0, h, h)?,
        l2.submatrix_mut(0, 0, h, h)?,
        par,
        frame,
    )
}

#[cold]
fn exact_trmm_lower_left(
    mut dst: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z_src: Option<MatRef<'_, f64>>,
) -> Result<()> {
    let (m, n) = dst.shape();
    for commit in [false, true] {
        for j in 0..n {
            for i in (0..m).rev() {
                let z = z_src.unwrap_or_else(|| dst.as_ref());
                let val = sum_triple_products((0..=i).map(|p| [l[(i, p)], z[(p, j)], 1.0]))?;
                if commit {
                    dst[(i, j)] = val;
                }
            }
        }
    }
    Ok(())
}

#[cold]
fn exact_trmm_lower_lower(
    mut dst: MatMut<'_, f64>,
    l1: MatRef<'_, f64>,
    l2_src: Option<MatRef<'_, f64>>,
) -> Result<()> {
    let n = dst.nrows();
    for commit in [false, true] {
        for j in 0..n {
            for i in (j..n).rev() {
                let l2 = l2_src.unwrap_or_else(|| dst.as_ref());
                let val = sum_triple_products((j..=i).map(|p| [l1[(i, p)], l2[(p, j)], 1.0]))?;
                if commit {
                    dst[(i, j)] = val;
                }
            }
            if commit {
                for i in 0..j {
                    dst[(i, j)] = 0.0;
                }
            }
        }
    }
    Ok(())
}

/// Sufficient 64-byte aligned scratch capacity in bytes for any lower-triangular matrix product
/// routine producing an `m × n` output under execution policy `par`.
///
/// Covers [`trmm_lower_left_into`], [`trmm_lower_left_in_place`], [`trmm_lower_t_right_into`],
/// [`trmm_lower_t_right_in_place`], and (when `m == n`) [`trmm_lower_lower_into`] and
/// [`trmm_lower_lower_in_place`] across all strided layouts and both scalar and SIMD backends.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the byte budget overflows.
pub fn trmm_workspace_bytes<'exec>(
    m: usize,
    n: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if m == 0 || n == 0 {
        return Ok(0);
    }
    par.into().run(|par| trmm_workspace_bytes_par(m, n, par))
}

/// Compute the left lower-triangular matrix product $\text{out} \leftarrow L Z$ using a reusable
/// 64-byte aligned [`Workspace`] (`0` heap allocations after warm-up or [`trmm_workspace_bytes`]
/// pre-allocation). Strictly ignores the strict upper triangle ($i < j$) of `l`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::trmm_lower_left_into;
/// use linearspan_core::{Error, Mat, MatRef, Par, Workspace};
///
/// let l = MatRef::from_row_major_slice(&[2.0, f64::NAN, 3.0, 4.0], 2, 2)?;
/// let z = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
/// let mut out = Mat::try_zeros(2, 2)?;
/// let mut ws = Workspace::new();
///
/// trmm_lower_left_into(out.as_mut(), l, z, Par::Seq, &mut ws)?;
/// assert_eq!([out[(0, 0)], out[(0, 1)], out[(1, 0)], out[(1, 1)]], [2.0, 4.0, 15.0, 22.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::InvalidInput`] on factor
/// byte overflow, [`Error::NonFiniteInput`] if the lower triangle of `l` or any entry of `z` is
/// non-finite, [`Error::NumericalInstability`] on overflow or nonzero underflow, or
/// [`Error::AllocationFailed`] on workspace failure, leaving `out` untouched on error.
pub fn trmm_lower_left_into<'exec>(
    out: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let m = validate_square_mat(l)?;
    check_dim("trmm_lower_left z.nrows vs l.ncols", m, z.nrows())?;
    check_dim("trmm_lower_left out.nrows vs l.nrows", m, out.nrows())?;
    check_dim(
        "trmm_lower_left out.ncols vs z.ncols",
        z.ncols(),
        out.ncols(),
    )?;
    check_factor_size(l)?;
    check_factor_size(z)?;
    let ordinary_l = check_ordinary_lower("l", l)?;
    let ordinary_z = check_ordinary_dense("z", z)?;
    if out.is_empty() {
        return Ok(());
    }
    if !(ordinary_l && ordinary_z) {
        return exact_trmm_lower_left(out, l, Some(z));
    }
    if m <= TRMM_NB {
        let _ = (par, ws);
        trmm_lower_left_unblocked_acc(false, out, l, z);
        return Ok(());
    }
    let n = z.ncols();
    par.into().run(|par| {
        let frame = ws.try_scope(left_gemm_bytes(m, n, par)?)?;
        trmm_lower_left_into_impl(out, l, z, par, frame)
    })
}

/// Compute $Z \leftarrow L Z$ in place from bottom to top without clobbering unread rows (`0`
/// heap allocations after [`Workspace`] warm-up), ignoring the strict upper triangle of `l`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::InvalidInput`] on factor
/// byte overflow, [`Error::NonFiniteInput`] if the lower triangle of `l` or any entry of `z` is
/// non-finite, [`Error::NumericalInstability`] on overflow or nonzero underflow, or
/// [`Error::AllocationFailed`] on workspace failure, leaving `z` untouched on error.
pub fn trmm_lower_left_in_place<'exec>(
    l: MatRef<'_, f64>,
    z: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let m = validate_square_mat(l)?;
    check_dim("trmm_lower_left z.nrows vs l.ncols", m, z.nrows())?;
    check_factor_size(l)?;
    check_factor_size(z.as_ref())?;
    let ordinary_l = check_ordinary_lower("l", l)?;
    let ordinary_z = check_ordinary_dense("z", z.as_ref())?;
    if z.is_empty() {
        return Ok(());
    }
    if !(ordinary_l && ordinary_z) {
        return exact_trmm_lower_left(z, l, None);
    }
    if m <= TRMM_NB {
        let _ = (par, ws);
        trmm_lower_left_unblocked_in_place(l, z);
        return Ok(());
    }
    let n = z.ncols();
    par.into().run(|par| {
        let frame = ws.try_scope(left_in_place_bytes(m, n, par)?)?;
        trmm_lower_left_in_place_impl(l, z, par, frame)
    })
}

/// Compute the right transposed lower-triangular product $\text{out} \leftarrow Z L^\top$ using a
/// reusable [`Workspace`] (`0` heap allocations after warm-up), ignoring the strict upper of `l`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::InvalidInput`] on factor
/// byte overflow, [`Error::NonFiniteInput`] if any entry of `z` or the lower triangle of `l` is
/// non-finite, [`Error::NumericalInstability`] on overflow or nonzero underflow, or
/// [`Error::AllocationFailed`] on workspace failure, leaving `out` untouched on error.
pub fn trmm_lower_t_right_into<'exec>(
    out: MatMut<'_, f64>,
    z: MatRef<'_, f64>,
    l: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_square_mat(l)?;
    check_dim("trmm_lower_t_right z.ncols vs l.nrows", n, z.ncols())?;
    check_dim(
        "trmm_lower_t_right out.nrows vs z.nrows",
        z.nrows(),
        out.nrows(),
    )?;
    check_dim("trmm_lower_t_right out.ncols vs l.ncols", n, out.ncols())?;
    check_factor_size(z)?;
    check_factor_size(l)?;
    let ordinary_z = check_ordinary_dense("z", z)?;
    let ordinary_l = check_ordinary_lower("l", l)?;
    if out.is_empty() {
        return Ok(());
    }
    if !(ordinary_z && ordinary_l) {
        return exact_trmm_lower_left(out.transpose_mut(), l, Some(z.transpose()));
    }
    if n <= TRMM_NB {
        let _ = (par, ws);
        trmm_lower_left_unblocked_acc(false, out.transpose_mut(), l, z.transpose());
        return Ok(());
    }
    let m = z.nrows();
    par.into().run(|par| {
        let frame = ws.try_scope(left_gemm_bytes(n, m, par)?)?;
        trmm_lower_left_into_impl(out.transpose_mut(), l, z.transpose(), par, frame)
    })
}

/// Compute $Z \leftarrow Z L^\top$ in place from right to left without clobbering unread columns
/// (`0` heap allocations after [`Workspace`] warm-up), ignoring the strict upper triangle of `l`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::{trmm_lower_left_in_place, trmm_lower_t_right_in_place};
/// use linearspan_core::{Error, Mat, MatRef, Par, Workspace};
///
/// let l = MatRef::from_row_major_slice(&[2.0, 0.0, 3.0, 4.0], 2, 2)?;
/// let mut z = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
/// let mut ws = Workspace::new();
///
/// trmm_lower_left_in_place(l, z.as_mut(), Par::Seq, &mut ws)?;
/// trmm_lower_t_right_in_place(l, z.as_mut(), Par::Seq, &mut ws)?;
/// assert_eq!([z[(0, 0)], z[(0, 1)], z[(1, 0)], z[(1, 1)]], [4.0, 22.0, 30.0, 133.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::InvalidInput`] on factor
/// byte overflow, [`Error::NonFiniteInput`] if the lower triangle of `l` or any entry of `z` is
/// non-finite, [`Error::NumericalInstability`] on overflow or nonzero underflow, or
/// [`Error::AllocationFailed`] on workspace failure, leaving `z` untouched on error.
pub fn trmm_lower_t_right_in_place<'exec>(
    l: MatRef<'_, f64>,
    z: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_square_mat(l)?;
    check_dim("trmm_lower_t_right z.ncols vs l.nrows", n, z.ncols())?;
    check_factor_size(l)?;
    check_factor_size(z.as_ref())?;
    let ordinary_l = check_ordinary_lower("l", l)?;
    let ordinary_z = check_ordinary_dense("z", z.as_ref())?;
    if z.is_empty() {
        return Ok(());
    }
    if !(ordinary_l && ordinary_z) {
        return exact_trmm_lower_left(z.transpose_mut(), l, None);
    }
    if n <= TRMM_NB {
        let _ = (par, ws);
        trmm_lower_left_unblocked_in_place(l, z.transpose_mut());
        return Ok(());
    }
    let m = z.nrows();
    par.into().run(|par| {
        let frame = ws.try_scope(left_in_place_bytes(n, m, par)?)?;
        trmm_lower_left_in_place_impl(l, z.transpose_mut(), par, frame)
    })
}

/// Compute the lower-by-lower triangular product $\text{out} \leftarrow L_1 L_2$ in
/// $\approx n^3 / 6$ multiply-adds (`0` heap allocations after [`Workspace`] warm-up), ignoring
/// strict upper entries of `l1` and `l2` and zeroing the strict upper triangle of `out`.
///
/// # Examples
///
/// ```
/// use linearspan_blas::trmm_lower_lower_into;
/// use linearspan_core::{Error, Mat, MatRef, Par, Workspace};
///
/// let l = MatRef::from_row_major_slice(&[2.0, f64::NAN, 3.0, 4.0], 2, 2)?;
/// let mut out = Mat::try_zeros(2, 2)?;
/// let mut ws = Workspace::new();
///
/// trmm_lower_lower_into(out.as_mut(), l, l, Par::Seq, &mut ws)?;
/// assert_eq!([out[(0, 0)], out[(0, 1)], out[(1, 0)], out[(1, 1)]], [4.0, 0.0, 18.0, 16.0]);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::InvalidInput`] on factor
/// byte overflow, [`Error::NonFiniteInput`] if the lower triangle of `l1` or `l2` is non-finite,
/// [`Error::NumericalInstability`] on overflow or nonzero underflow, or [`Error::AllocationFailed`]
/// on workspace failure, leaving `out` untouched on error.
pub fn trmm_lower_lower_into<'exec>(
    out: MatMut<'_, f64>,
    l1: MatRef<'_, f64>,
    l2: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_square_mat(l1)?;
    check_dim(
        "trmm_lower_lower l2.nrows vs l1.ncols",
        n,
        validate_square_mat(l2)?,
    )?;
    check_dim(
        "trmm_lower_lower out.nrows vs l1.nrows",
        n,
        validate_square_mat(out.as_ref())?,
    )?;
    check_factor_size(l1)?;
    check_factor_size(l2)?;
    let ordinary_l1 = check_ordinary_lower("l1", l1)?;
    let ordinary_l2 = if same_view(l1, l2) {
        ordinary_l1
    } else {
        check_ordinary_lower("l2", l2)?
    };
    if n == 0 {
        return Ok(());
    }
    if !(ordinary_l1 && ordinary_l2) {
        return exact_trmm_lower_lower(out, l1, Some(l2));
    }
    if n <= TRMM_NB {
        let _ = (par, ws);
        trmm_lower_lower_unblocked_into(out, l1, l2);
        return Ok(());
    }
    par.into().run(|par| {
        let frame = ws.try_scope(left_gemm_bytes(n, n, par)?)?;
        trmm_lower_lower_into_impl(out, l1, l2, par, frame)
    })
}

/// Compute $L_2 \leftarrow L_1 L_2$ in place (`0` heap allocations after [`Workspace`] warm-up),
/// ignoring strict upper entries of `l1` and `l2` and zeroing the strict upper triangle of `l2`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::InvalidInput`] on factor
/// byte overflow, [`Error::NonFiniteInput`] if the lower triangle of `l1` or `l2` is non-finite,
/// [`Error::NumericalInstability`] on overflow or nonzero underflow, or [`Error::AllocationFailed`]
/// on workspace failure, leaving `l2` untouched on error.
pub fn trmm_lower_lower_in_place<'exec>(
    l1: MatRef<'_, f64>,
    l2: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_square_mat(l1)?;
    check_dim(
        "trmm_lower_lower l2.nrows vs l1.ncols",
        n,
        validate_square_mat(l2.as_ref())?,
    )?;
    check_factor_size(l1)?;
    check_factor_size(l2.as_ref())?;
    let ordinary_l1 = check_ordinary_lower("l1", l1)?;
    let ordinary_l2 = check_ordinary_lower("l2", l2.as_ref())?;
    if n == 0 {
        return Ok(());
    }
    if !(ordinary_l1 && ordinary_l2) {
        return exact_trmm_lower_lower(l2, l1, None);
    }
    if n <= TRMM_NB {
        let _ = (par, ws);
        trmm_lower_lower_unblocked_in_place(l1, l2);
        return Ok(());
    }
    par.into().run(|par| {
        let frame = ws.try_scope(left_in_place_bytes(n, n, par)?)?;
        trmm_lower_lower_in_place_impl(l1, l2, par, frame)
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Workspace, norm::scale_by_pow2_exp};

    use super::{
        TRMM_NB, trmm_lower_left_in_place, trmm_lower_left_into, trmm_lower_left_unblocked_acc,
        trmm_lower_lower_in_place, trmm_lower_lower_into, trmm_lower_lower_unblocked_into,
        trmm_lower_t_right_in_place, trmm_lower_t_right_into, trmm_workspace_bytes,
    };
    use crate::blas3::gemm;

    fn pow2(e: i32) -> f64 {
        scale_by_pow2_exp(1.0, e)
    }

    fn make_lower(n: usize, poison: f64, seed: usize) -> Mat<f64> {
        Mat::from_fn(n, n, |i, j| {
            if i < j {
                poison
            } else if i == j {
                1.25 + ((i * 3 + seed) % 7) as f64 * 0.25
            } else {
                (((i * 11 + j * 17 + seed * 5) % 29) as f64 - 14.0) / 32.0
            }
        })
    }

    fn clean_lower_copy(l: MatRef<'_, f64>) -> Mat<f64> {
        Mat::from_fn(
            l.nrows(),
            l.ncols(),
            |i, j| {
                if i < j { 0.0 } else { l[(i, j)] }
            },
        )
    }

    fn make_dense(m: usize, n: usize, seed: usize) -> Mat<f64> {
        Mat::from_fn(m, n, |i, j| {
            (((i * 13 + j * 23 + seed * 7) % 37) as f64 - 18.0) / 16.0
        })
    }

    fn assert_mat_bits_eq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
        assert_eq!(a.shape(), b.shape());
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                assert_eq!(
                    a[(i, j)].to_bits(),
                    b[(i, j)].to_bits(),
                    "bit mismatch at ({i}, {j}) for shape {:?}: {} vs {}",
                    a.shape(),
                    a[(i, j)],
                    b[(i, j)]
                );
            }
        }
    }

    fn assert_mat_close(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: f64) {
        assert_eq!(a.shape(), b.shape());
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                let diff = (a[(i, j)] - b[(i, j)]).abs();
                let scale = 1.0_f64.max(a[(i, j)].abs()).max(b[(i, j)].abs());
                assert!(
                    diff <= tol * scale,
                    "mismatch at ({i}, {j}) for shape {:?}: {} vs {} (diff={diff:e})",
                    a.shape(),
                    a[(i, j)],
                    b[(i, j)]
                );
            }
        }
    }

    #[test]
    fn issue_13_worked_examples_match_exact_values() {
        let mut ws = Workspace::new();
        let l_cm = Mat::from_row_major_slice(&[2.0, 0.0, 3.0, 4.0], 2, 2)
            .unwrap()
            .as_ref()
            .to_owned_mat();
        let l_rm = l_cm.to_row_major();
        let z_cm = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)
            .unwrap()
            .as_ref()
            .to_owned_mat();
        let z_rm = z_cm.to_row_major();

        let want_lz = Mat::from_row_major_slice(&[2.0, 4.0, 15.0, 22.0], 2, 2).unwrap();
        let want_zlt = Mat::from_row_major_slice(&[2.0, 11.0, 6.0, 25.0], 2, 2).unwrap();
        let want_lzlt = Mat::from_row_major_slice(&[4.0, 22.0, 30.0, 133.0], 2, 2).unwrap();
        let want_ll = Mat::from_row_major_slice(&[4.0, 0.0, 18.0, 16.0], 2, 2).unwrap();

        for l in [l_cm.as_ref(), l_rm.as_ref()] {
            for z in [z_cm.as_ref(), z_rm.as_ref()] {
                // 1. L * Z (into & in-place)
                let mut out_lz = Mat::from_fn(2, 2, |_, _| f64::NAN);
                trmm_lower_left_into(out_lz.as_mut(), l, z, Par::Seq, &mut ws).unwrap();
                assert_eq!(out_lz.as_ref(), want_lz.as_ref());

                let mut z_ip = z.to_owned_mat();
                trmm_lower_left_in_place(l, z_ip.as_mut(), Par::Seq, &mut ws).unwrap();
                assert_eq!(z_ip.as_ref(), want_lz.as_ref());

                // 2. Z * L^T (into & in-place) and full L * Z * L^T sandwich
                let mut out_zlt = Mat::from_fn_row_major(2, 2, |_, _| f64::NAN);
                trmm_lower_t_right_into(out_zlt.as_mut(), z, l, Par::Seq, &mut ws).unwrap();
                assert_eq!(out_zlt.as_ref(), want_zlt.as_ref());

                let mut sandwich = z.to_owned_mat().to_row_major();
                trmm_lower_left_in_place(l, sandwich.as_mut(), Par::Seq, &mut ws).unwrap();
                trmm_lower_t_right_in_place(l, sandwich.as_mut(), Par::Seq, &mut ws).unwrap();
                assert_eq!(sandwich.as_ref(), want_lzlt.as_ref());

                let mut sandwich_alt = Mat::zeros(2, 2);
                trmm_lower_left_into(
                    sandwich_alt.as_mut(),
                    l,
                    out_zlt.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                assert_eq!(sandwich_alt.as_ref(), want_lzlt.as_ref());
            }

            // 3. L * L (into & in-place)
            let mut out_ll = Mat::from_fn(2, 2, |_, _| f64::NAN);
            trmm_lower_lower_into(out_ll.as_mut(), l, l, Par::Seq, &mut ws).unwrap();
            assert_eq!(out_ll.as_ref(), want_ll.as_ref());

            let mut l_ip_cm = l.to_owned_mat();
            trmm_lower_lower_in_place(l, l_ip_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            assert_eq!(l_ip_cm.as_ref(), want_ll.as_ref());

            let mut l_ip_rm = l.to_owned_mat().to_row_major();
            trmm_lower_lower_in_place(l, l_ip_rm.as_mut(), Par::Seq, &mut ws).unwrap();
            assert_eq!(l_ip_rm.as_ref(), want_ll.as_ref());
        }
    }

    #[test]
    fn poisoned_strict_upper_triangles_and_uninitialized_outputs_are_ignored() {
        let mut ws = Workspace::new();
        let sizes: &[usize] = if cfg!(miri) {
            &[1, 2, 16, 17, 35]
        } else {
            &[1, 2, 7, 16, 17, 32, 33, 64, 71]
        };
        let poisons = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(f64::NAN.to_bits() | 0xdead),
        ];

        for &n in sizes {
            let l1_poison = Mat::from_fn(n, n, |i, j| {
                if i < j {
                    poisons[(i * 7 + j) % poisons.len()]
                } else if i == j {
                    1.5 + (i % 5) as f64 * 0.25
                } else {
                    ((i + j * 3) % 11) as f64 * 0.125 - 0.5
                }
            });
            let l2_poison = Mat::from_fn_row_major(n, n, |i, j| {
                if i < j {
                    poisons[(i + j * 5 + 1) % poisons.len()]
                } else if i == j {
                    0.75 + (i % 4) as f64 * 0.5
                } else {
                    ((i * 5 + j) % 13) as f64 * 0.125 - 0.75
                }
            });
            let l1_clean = clean_lower_copy(l1_poison.as_ref());
            let l2_clean = clean_lower_copy(l2_poison.as_ref());
            let z_rect = make_dense(n, (n % 9) + 3, n);
            let z_wide = make_dense((n % 9) + 3, n, n + 1);

            let want_left = gemm(l1_clean.as_ref(), z_rect.as_ref(), Par::Seq).unwrap();
            let want_right =
                gemm(z_wide.as_ref(), l1_clean.as_ref().transpose(), Par::Seq).unwrap();
            let want_ll = gemm(l1_clean.as_ref(), l2_clean.as_ref(), Par::Seq).unwrap();

            // Left into & in-place (both layouts of L and output)
            for l_view in [l1_poison.as_ref(), l1_poison.to_row_major().as_ref()] {
                let mut out = Mat::from_fn(z_rect.nrows(), z_rect.ncols(), |i, j| {
                    poisons[(i + j) % poisons.len()]
                });
                trmm_lower_left_into(out.as_mut(), l_view, z_rect.as_ref(), Par::Seq, &mut ws)
                    .unwrap();
                assert_mat_close(out.as_ref(), want_left.as_ref(), 1e-12);

                let mut z_ip = z_rect.to_row_major();
                trmm_lower_left_in_place(l_view, z_ip.as_mut(), Par::Seq, &mut ws).unwrap();
                assert_mat_bits_eq(z_ip.as_ref(), out.as_ref());
            }

            // Right transposed into & in-place
            let mut out_r = Mat::from_fn_row_major(z_wide.nrows(), z_wide.ncols(), |i, j| {
                poisons[(i + 2 * j) % poisons.len()]
            });
            trmm_lower_t_right_into(
                out_r.as_mut(),
                z_wide.as_ref(),
                l1_poison.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_mat_close(out_r.as_ref(), want_right.as_ref(), 1e-12);

            let mut z_r_ip = z_wide.clone();
            trmm_lower_t_right_in_place(l1_poison.as_ref(), z_r_ip.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            assert_mat_bits_eq(z_r_ip.as_ref(), out_r.as_ref());

            // Lower × lower into & in-place (with poisoned strict upper in BOTH L1 and L2!)
            let mut out_ll = Mat::from_fn(n, n, |i, j| poisons[(3 * i + j) % poisons.len()]);
            trmm_lower_lower_into(
                out_ll.as_mut(),
                l1_poison.as_ref(),
                l2_poison.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_mat_close(out_ll.as_ref(), want_ll.as_ref(), 1e-12);
            for j in 0..n {
                for i in 0..j {
                    assert_eq!(out_ll[(i, j)].to_bits(), 0);
                }
            }

            for mut l2_ip in [l2_poison.as_ref().to_owned_mat(), l2_poison.clone()] {
                trmm_lower_lower_in_place(l1_poison.as_ref(), l2_ip.as_mut(), Par::Seq, &mut ws)
                    .unwrap();
                assert_mat_bits_eq(l2_ip.as_ref(), out_ll.as_ref());
            }
        }
    }

    #[test]
    fn rectangular_empty_singleton_and_strided_submatrix_views() {
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[
                (0, 0),
                (0, 4),
                (4, 0),
                (1, 1),
                (1, 7),
                (7, 1),
                (19, 5),
                (5, 19),
            ]
        } else {
            &[
                (0, 0),
                (0, 5),
                (5, 0),
                (1, 1),
                (1, 9),
                (9, 1),
                (53, 7),
                (7, 53),
                (73, 19),
                (19, 73),
            ]
        };
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 71);

        for &(m, n) in shapes {
            let l_left = make_lower(m, sentinel, m + 1);
            let l_left_clean = clean_lower_copy(l_left.as_ref());
            let l_right = make_lower(n, sentinel, n + 2);
            let l_right_clean = clean_lower_copy(l_right.as_ref());
            let z = make_dense(m, n, m + n + 3);

            let want_left = gemm(l_left_clean.as_ref(), z.as_ref(), Par::Seq).unwrap();
            let want_right =
                gemm(z.as_ref(), l_right_clean.as_ref().transpose(), Par::Seq).unwrap();

            // Embed `z` and `out` inside general non-unit strided buffers (`row_stride = 2`)
            // surrounded by sentinel NaN payloads to verify zero out-of-view writes.
            let rs = 2_usize;
            let cs = 2 * m.max(1) + 3;
            let buf_len = 2 + cs * n.max(1) + 4;
            let mut z_buf = vec![sentinel; buf_len];
            for j in 0..n {
                for i in 0..m {
                    z_buf[1 + i * rs + j * cs] = z[(i, j)];
                }
            }
            let mut ip_left_buf = z_buf.clone();
            let mut ip_right_buf = z_buf.clone();
            let mut out_buf = vec![sentinel; buf_len];

            {
                let z_strided = MatRef::from_strided_slice(&z_buf[1..], m, n, rs, cs).unwrap();
                let out_strided =
                    MatMut::from_strided_slice_mut(&mut out_buf[1..], m, n, rs, cs).unwrap();
                trmm_lower_left_into(
                    out_strided,
                    l_left.as_ref(),
                    z_strided,
                    Par::Threads(2),
                    &mut ws,
                )
                .unwrap();
                let out_check = MatRef::from_strided_slice(&out_buf[1..], m, n, rs, cs).unwrap();
                assert_mat_close(out_check, want_left.as_ref(), 1e-12);

                let z_ip_left =
                    MatMut::from_strided_slice_mut(&mut ip_left_buf[1..], m, n, rs, cs).unwrap();
                trmm_lower_left_in_place(l_left.as_ref(), z_ip_left, Par::Threads(2), &mut ws)
                    .unwrap();
                let ip_left_check =
                    MatRef::from_strided_slice(&ip_left_buf[1..], m, n, rs, cs).unwrap();
                assert_mat_bits_eq(ip_left_check, out_check);
            }

            {
                let z_strided = MatRef::from_strided_slice(&z_buf[1..], m, n, rs, cs).unwrap();
                let out_strided =
                    MatMut::from_strided_slice_mut(&mut out_buf[1..], m, n, rs, cs).unwrap();
                trmm_lower_t_right_into(
                    out_strided,
                    z_strided,
                    l_right.as_ref(),
                    Par::Threads(2),
                    &mut ws,
                )
                .unwrap();
                let out_check = MatRef::from_strided_slice(&out_buf[1..], m, n, rs, cs).unwrap();
                assert_mat_close(out_check, want_right.as_ref(), 1e-12);

                let z_ip_right =
                    MatMut::from_strided_slice_mut(&mut ip_right_buf[1..], m, n, rs, cs).unwrap();
                trmm_lower_t_right_in_place(l_right.as_ref(), z_ip_right, Par::Threads(2), &mut ws)
                    .unwrap();
                let ip_right_check =
                    MatRef::from_strided_slice(&ip_right_buf[1..], m, n, rs, cs).unwrap();
                assert_mat_bits_eq(ip_right_check, out_check);
            }

            // Every non-view slot (leading, inter-element gaps, trailing) must keep sentinel bits.
            for buf in [&out_buf, &ip_left_buf, &ip_right_buf] {
                let mut used = vec![false; buf.len()];
                for j in 0..n {
                    for i in 0..m {
                        used[1 + i * rs + j * cs] = true;
                    }
                }
                for (idx, &val) in buf.iter().enumerate() {
                    if !used[idx] {
                        assert_eq!(
                            val.to_bits(),
                            sentinel.to_bits(),
                            "padding corrupted at slot {idx} for shape ({m}, {n})"
                        );
                    }
                }
            }
        }

        // Also verify padded col-major and padded row-major submatrix views on L1 * L2 (including 0x0 and 1x1).
        let ll_sizes: &[usize] = if cfg!(miri) {
            &[0, 1, 19]
        } else {
            &[0, 1, 16, 35, 67]
        };
        for &n in ll_sizes {
            let big = n + 4;
            let mut l1_big = Mat::from_fn(big, big, |_, _| sentinel);
            let mut l2_big = Mat::from_fn_row_major(big, big, |_, _| sentinel);
            let mut out_big = Mat::from_fn_row_major(big, big, |_, _| sentinel);
            // Fill strict upper of subviews with NaN/Inf to ensure subview upper entries are ignored.
            for j in 0..n {
                for i in 0..j {
                    l1_big[(2 + i, 1 + j)] = f64::NAN;
                    l2_big[(1 + i, 2 + j)] = f64::INFINITY;
                }
                for i in j..n {
                    l1_big[(2 + i, 1 + j)] = ((i + j + 1) % 7) as f64 * 0.25 + 0.5;
                    l2_big[(1 + i, 2 + j)] = ((i * 2 + j + 3) % 9) as f64 * 0.25 - 0.5;
                }
            }
            let out_before = out_big.clone();
            let l2_before = l2_big.clone();
            let want = {
                let l1_sub = l1_big.as_ref().submatrix(2, 1, n, n).unwrap();
                let l2_sub = l2_big.as_ref().submatrix(1, 2, n, n).unwrap();
                let want = gemm(
                    clean_lower_copy(l1_sub).as_ref(),
                    clean_lower_copy(l2_sub).as_ref(),
                    Par::Seq,
                )
                .unwrap();

                trmm_lower_lower_into(
                    out_big.as_mut().submatrix_mut(1, 1, n, n).unwrap(),
                    l1_sub,
                    l2_sub,
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                want
            };
            assert_mat_close(
                out_big.as_ref().submatrix(1, 1, n, n).unwrap(),
                want.as_ref(),
                1e-12,
            );
            for c in 0..big {
                for r in 0..big {
                    if !(1..1 + n).contains(&r) || !(1..1 + n).contains(&c) {
                        assert_eq!(out_big[(r, c)].to_bits(), out_before[(r, c)].to_bits());
                        assert_eq!(out_big[(r, c)].to_bits(), sentinel.to_bits());
                    }
                }
            }

            let l1_sub = l1_big.as_ref().submatrix(2, 1, n, n).unwrap();
            trmm_lower_lower_in_place(
                l1_sub,
                l2_big.as_mut().submatrix_mut(1, 2, n, n).unwrap(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_mat_bits_eq(
                l2_big.as_ref().submatrix(1, 2, n, n).unwrap(),
                out_big.as_ref().submatrix(1, 1, n, n).unwrap(),
            );
            for c in 0..big {
                for r in 0..big {
                    if !(1..1 + n).contains(&r) || !(2..2 + n).contains(&c) {
                        assert_eq!(l2_big[(r, c)].to_bits(), l2_before[(r, c)].to_bits());
                        assert_eq!(l2_big[(r, c)].to_bits(), sentinel.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn blocked_matches_unblocked_across_sizes_0_through_80() {
        let mut ws = Workspace::new();
        let sizes: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 49]
        } else {
            (0..=80).collect()
        };

        for s in sizes {
            let other = (s * 3 + 5) % 39;
            let l_s = make_lower(s, f64::NAN, s);
            let l2_s = make_lower(s, f64::INFINITY, s + 100);
            let z_left = make_dense(s, other, s + 200);
            let z_right = make_dense(other, s, s + 300);

            // 1. Left lower: L (s × s) * Z (s × other)
            let mut oracle_left = Mat::zeros(s, other);
            for j in 0..other {
                for i in 0..s {
                    let mut sum = 0.0_f64;
                    for p in 0..=i {
                        sum = l_s[(i, p)].mul_add(z_left[(p, j)], sum);
                    }
                    oracle_left[(i, j)] = sum;
                }
            }

            let mut got_left = Mat::from_fn(s, other, |_, _| f64::NAN);
            trmm_lower_left_into(
                got_left.as_mut(),
                l_s.as_ref(),
                z_left.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let mut got_left_par = Mat::zeros_row_major(s, other);
            trmm_lower_left_into(
                got_left_par.as_mut(),
                l_s.to_row_major().as_ref(),
                z_left.to_row_major().as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            let mut ip_left_cm = z_left.clone();
            trmm_lower_left_in_place(l_s.as_ref(), ip_left_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut ip_left_rm = z_left.to_row_major();
            trmm_lower_left_in_place(l_s.as_ref(), ip_left_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();

            assert_mat_bits_eq(got_left.as_ref(), got_left_par.as_ref());
            assert_mat_bits_eq(got_left.as_ref(), ip_left_cm.as_ref());
            assert_mat_bits_eq(got_left.as_ref(), ip_left_rm.as_ref());
            if s <= crate::simd::PRODUCT_DEPTH {
                assert_mat_bits_eq(got_left.as_ref(), oracle_left.as_ref());
            } else {
                assert_mat_close(got_left.as_ref(), oracle_left.as_ref(), 1e-12);
            }

            // 2. Right transposed lower: Z (other × s) * L^T (s × s)
            let mut oracle_right = Mat::zeros(other, s);
            for j in 0..s {
                for i in 0..other {
                    let mut sum = 0.0_f64;
                    for p in 0..=j {
                        sum = z_right[(i, p)].mul_add(l_s[(j, p)], sum);
                    }
                    oracle_right[(i, j)] = sum;
                }
            }

            let mut got_right = Mat::from_fn(other, s, |_, _| f64::NAN);
            trmm_lower_t_right_into(
                got_right.as_mut(),
                z_right.as_ref(),
                l_s.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let mut got_right_rm = Mat::zeros_row_major(other, s);
            trmm_lower_t_right_into(
                got_right_rm.as_mut(),
                z_right.to_row_major().as_ref(),
                l_s.to_row_major().as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            let mut ip_right_cm = z_right.clone();
            trmm_lower_t_right_in_place(l_s.as_ref(), ip_right_cm.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let mut ip_right_rm = z_right.to_row_major();
            trmm_lower_t_right_in_place(
                l_s.as_ref(),
                ip_right_rm.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            assert_mat_bits_eq(got_right.as_ref(), got_right_rm.as_ref());
            assert_mat_bits_eq(got_right.as_ref(), ip_right_cm.as_ref());
            assert_mat_bits_eq(got_right.as_ref(), ip_right_rm.as_ref());
            if s <= crate::simd::PRODUCT_DEPTH {
                assert_mat_bits_eq(got_right.as_ref(), oracle_right.as_ref());
            } else {
                assert_mat_close(got_right.as_ref(), oracle_right.as_ref(), 1e-12);
            }

            // 3. Lower × lower: L1 (s × s) * L2 (s × s)
            let mut oracle_ll = Mat::zeros(s, s);
            for j in 0..s {
                for i in j..s {
                    let mut sum = 0.0_f64;
                    for p in j..=i {
                        sum = l_s[(i, p)].mul_add(l2_s[(p, j)], sum);
                    }
                    oracle_ll[(i, j)] = sum;
                }
            }

            let mut got_ll = Mat::from_fn(s, s, |_, _| f64::NAN);
            trmm_lower_lower_into(
                got_ll.as_mut(),
                l_s.as_ref(),
                l2_s.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let mut got_ll_rm = Mat::zeros_row_major(s, s);
            trmm_lower_lower_into(
                got_ll_rm.as_mut(),
                l_s.to_row_major().as_ref(),
                l2_s.to_row_major().as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();
            let mut ip_ll_cm = l2_s.clone();
            trmm_lower_lower_in_place(l_s.as_ref(), ip_ll_cm.as_mut(), Par::Seq, &mut ws).unwrap();
            let mut ip_ll_rm = l2_s.to_row_major();
            trmm_lower_lower_in_place(l_s.as_ref(), ip_ll_rm.as_mut(), Par::Threads(4), &mut ws)
                .unwrap();

            assert_mat_bits_eq(got_ll.as_ref(), got_ll_rm.as_ref());
            assert_mat_bits_eq(got_ll.as_ref(), ip_ll_cm.as_ref());
            assert_mat_bits_eq(got_ll.as_ref(), ip_ll_rm.as_ref());
            if s <= TRMM_NB {
                assert_mat_bits_eq(got_ll.as_ref(), oracle_ll.as_ref());
            } else {
                assert_mat_close(got_ll.as_ref(), oracle_ll.as_ref(), 1e-12);
                for j in 0..s {
                    for i in 0..j {
                        assert_eq!(got_ll[(i, j)].to_bits(), 0);
                    }
                }
            }
        }

        // Exercise > TRMM_NB scalar fallback branches of unblocked helpers directly too.
        let l_big = make_lower(TRMM_NB + 3, f64::NAN, 99);
        let z_big = make_dense(TRMM_NB + 3, 5, 98);
        let mut unblk_out = Mat::zeros(TRMM_NB + 3, 5);
        trmm_lower_left_unblocked_acc(false, unblk_out.as_mut(), l_big.as_ref(), z_big.as_ref());
        let mut blk_out = Mat::zeros(TRMM_NB + 3, 5);
        trmm_lower_left_into(
            blk_out.as_mut(),
            l_big.as_ref(),
            z_big.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_mat_close(unblk_out.as_ref(), blk_out.as_ref(), 1e-12);

        let mut unblk_ll = Mat::from_fn(TRMM_NB + 3, TRMM_NB + 3, |_, _| f64::NAN);
        trmm_lower_lower_unblocked_into(unblk_ll.as_mut(), l_big.as_ref(), l_big.as_ref());
        let mut blk_ll = Mat::zeros(TRMM_NB + 3, TRMM_NB + 3);
        trmm_lower_lower_into(
            blk_ll.as_mut(),
            l_big.as_ref(),
            l_big.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_mat_close(unblk_ll.as_ref(), blk_ll.as_ref(), 1e-12);
    }

    #[test]
    fn workspace_bytes_preallocation_prevents_growth() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 0), (8, 8), (35, 35), (19, 37), (37, 19)]
        } else {
            &[
                (0, 0),
                (1, 1),
                (16, 16),
                (17, 17),
                (32, 32),
                (33, 33),
                (64, 64),
                (79, 79),
                (37, 69),
                (69, 37),
            ]
        };

        for par in [Par::Seq, Par::Threads(4)] {
            for &(m, n) in shapes {
                let bytes = trmm_workspace_bytes(m, n, par).unwrap();
                let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
                let cap_before = ws.capacity_bytes();

                let l_m = make_lower(m, f64::NAN, 1);
                let l_n = make_lower(n, f64::NAN, 2);
                let z = make_dense(m, n, 3);
                let mut out = Mat::zeros(m, n);

                trmm_lower_left_into(out.as_mut(), l_m.as_ref(), z.as_ref(), par, &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), cap_before);

                let mut z_ip = z.clone();
                trmm_lower_left_in_place(l_m.as_ref(), z_ip.as_mut(), par, &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), cap_before);

                trmm_lower_t_right_into(out.as_mut(), z.as_ref(), l_n.as_ref(), par, &mut ws)
                    .unwrap();
                assert_eq!(ws.capacity_bytes(), cap_before);

                let mut z_ip2 = z.to_row_major();
                trmm_lower_t_right_in_place(l_n.as_ref(), z_ip2.as_mut(), par, &mut ws).unwrap();
                assert_eq!(ws.capacity_bytes(), cap_before);

                if m == n {
                    trmm_lower_lower_into(out.as_mut(), l_m.as_ref(), l_n.as_ref(), par, &mut ws)
                        .unwrap();
                    assert_eq!(ws.capacity_bytes(), cap_before);

                    let mut l2_ip = l_n.clone();
                    trmm_lower_lower_in_place(l_m.as_ref(), l2_ip.as_mut(), par, &mut ws).unwrap();
                    assert_eq!(ws.capacity_bytes(), cap_before);
                }
            }
        }
    }

    #[test]
    fn extreme_scale_exact_recovery_and_fail_closed_overflow_underflow() {
        let mut ws = Workspace::new();
        let u = f64::from_bits(1);

        // 1. Exact recovery across super-f64::MAX cancellation and subnormal half-ULP sums.
        let l_cancel = Mat::from_row_major_slice(
            &[
                0.5,
                f64::NAN,
                f64::NAN,
                2.0,
                -2.0,
                f64::INFINITY,
                2.0,
                -2.0,
                1.0,
            ],
            3,
            3,
        )
        .unwrap();
        let z_cancel = Mat::from_col_major_slice(&[f64::MAX, f64::MAX, 7.0], 3, 1).unwrap();
        let mut out_cancel = Mat::from_fn(3, 1, |_, _| -99.0);
        trmm_lower_left_into(
            out_cancel.as_mut(),
            l_cancel.as_ref(),
            z_cancel.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out_cancel[(0, 0)], 0.5 * f64::MAX);
        assert_eq!(out_cancel[(1, 0)], 0.0);
        assert_eq!(out_cancel[(2, 0)], 7.0);

        let mut z_cancel_ip = z_cancel.clone();
        trmm_lower_left_in_place(l_cancel.as_ref(), z_cancel_ip.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        assert_mat_bits_eq(z_cancel_ip.as_ref(), out_cancel.as_ref());

        // Right transposed exact cancellation: Z_cancel^T * L_cancel^T == (L_cancel * Z_cancel)^T
        let mut z_cancel_t = z_cancel.as_ref().transpose().to_owned_mat();
        let mut out_cancel_t = Mat::zeros(1, 3);
        trmm_lower_t_right_into(
            out_cancel_t.as_mut(),
            z_cancel_t.as_ref(),
            l_cancel.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_mat_bits_eq(out_cancel_t.as_ref(), out_cancel.as_ref().transpose());
        trmm_lower_t_right_in_place(l_cancel.as_ref(), z_cancel_t.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        assert_mat_bits_eq(z_cancel_t.as_ref(), out_cancel_t.as_ref());

        // Subnormal half-ULP addition: 0.5 * u + 0.5 * u == u (whereas each alone flushes to 0).
        let l_sub = Mat::from_row_major_slice(&[1.0, f64::NAN, 0.5, 0.5], 2, 2).unwrap();
        let l2_sub = Mat::from_row_major_slice(&[u, f64::NAN, u, 1.0], 2, 2).unwrap();
        let mut out_sub = Mat::from_fn(2, 2, |_, _| 42.0);
        trmm_lower_lower_into(
            out_sub.as_mut(),
            l_sub.as_ref(),
            l2_sub.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out_sub[(0, 0)], u);
        assert_eq!(out_sub[(0, 1)].to_bits(), 0);
        assert_eq!(out_sub[(1, 0)], u);
        assert_eq!(out_sub[(1, 1)], 0.5);

        let mut l2_sub_ip = l2_sub.clone();
        trmm_lower_lower_in_place(l_sub.as_ref(), l2_sub_ip.as_mut(), Par::Seq, &mut ws).unwrap();
        assert_mat_bits_eq(l2_sub_ip.as_ref(), out_sub.as_ref());

        // Power-of-two extreme opposite scales: 2^600 * 2^-600 == 1.0.
        let l_pow = Mat::from_row_major_slice(&[pow2(600)], 1, 1).unwrap();
        let z_pow = Mat::from_row_major_slice(&[pow2(-600)], 1, 1).unwrap();
        let mut out_pow = Mat::zeros(1, 1);
        trmm_lower_left_into(
            out_pow.as_mut(),
            l_pow.as_ref(),
            z_pow.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(out_pow[(0, 0)], 1.0);

        // 2. Overflow AND unrepresentable nonzero underflow at a late entry (2, 2) must return
        //    Error::NumericalInstability WITHOUT mutating any earlier entry of `out` / `z` / `l2`!
        for (bad_scale, bad_val) in [(2.0, f64::MAX), (0.5, u)] {
            let l_bad = Mat::from_row_major_slice(
                &[
                    2.0,
                    f64::NAN,
                    f64::NAN,
                    1.0,
                    3.0,
                    f64::NAN,
                    0.0,
                    0.0,
                    bad_scale,
                ],
                3,
                3,
            )
            .unwrap();
            let mut z_bad = Mat::from_fn(3, 3, |i, j| {
                if (i, j) == (2, 2) {
                    bad_val
                } else if i < j {
                    0.0
                } else {
                    1.0 + (i + j) as f64
                }
            });
            let z_saved = z_bad.clone();
            let mut out = Mat::from_fn(3, 3, |i, j| -10.0 - (i * 3 + j) as f64);
            let out_saved = out.clone();

            for res in [
                trmm_lower_left_into(
                    out.as_mut(),
                    l_bad.as_ref(),
                    z_bad.as_ref(),
                    Par::Seq,
                    &mut ws,
                ),
                trmm_lower_left_in_place(l_bad.as_ref(), z_bad.as_mut(), Par::Seq, &mut ws),
                trmm_lower_t_right_into(
                    out.as_mut(),
                    z_bad.as_ref(),
                    l_bad.as_ref(),
                    Par::Seq,
                    &mut ws,
                ),
                trmm_lower_t_right_in_place(l_bad.as_ref(), z_bad.as_mut(), Par::Seq, &mut ws),
                trmm_lower_lower_into(
                    out.as_mut(),
                    l_bad.as_ref(),
                    z_bad.as_ref(),
                    Par::Seq,
                    &mut ws,
                ),
                trmm_lower_lower_in_place(l_bad.as_ref(), z_bad.as_mut(), Par::Seq, &mut ws),
            ] {
                assert!(matches!(res, Err(Error::NumericalInstability { .. })));
                assert_mat_bits_eq(out.as_ref(), out_saved.as_ref());
                assert_mat_bits_eq(z_bad.as_ref(), z_saved.as_ref());
            }
        }
    }

    #[test]
    fn fail_closed_dimension_mismatch_non_finite_and_oversized_broadcasts() {
        let mut ws = Workspace::new();
        let l2 = make_lower(2, 0.0, 1);
        let l3 = make_lower(3, 0.0, 2);
        let rect_2x3 = make_dense(2, 3, 3);
        let rect_3x2 = make_dense(3, 2, 4);

        let mut out_2x3 = Mat::from_fn(2, 3, |i, j| 100.0 + (i * 3 + j) as f64);
        let saved_2x3 = out_2x3.clone();
        let mut out_2x2 = Mat::from_fn(2, 2, |i, j| 200.0 + (i * 2 + j) as f64);
        let saved_2x2 = out_2x2.clone();

        // 1. Dimension mismatches leave destination untouched.
        for res in [
            // Non-square L
            trmm_lower_left_into(
                out_2x3.as_mut(),
                rect_2x3.as_ref(),
                rect_3x2.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_left_in_place(rect_2x3.as_ref(), out_2x3.as_mut(), Par::Seq, &mut ws),
            // Inner mismatch
            trmm_lower_left_into(
                out_2x3.as_mut(),
                l3.as_ref(),
                rect_2x3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_left_in_place(l3.as_ref(), out_2x3.as_mut(), Par::Seq, &mut ws),
            // Output row/col mismatch
            trmm_lower_left_into(
                out_2x2.as_mut(),
                l2.as_ref(),
                rect_2x3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_left_into(
                out_2x3.as_mut(),
                l3.as_ref(),
                Mat::zeros(3, 3).as_ref(),
                Par::Seq,
                &mut ws,
            ),
            // Right transposed mismatches
            trmm_lower_t_right_into(
                out_2x3.as_mut(),
                rect_2x3.as_ref(),
                rect_2x3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_t_right_into(
                out_2x3.as_mut(),
                rect_2x3.as_ref(),
                l2.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_t_right_into(
                out_2x2.as_mut(),
                rect_2x3.as_ref(),
                l3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_t_right_into(
                Mat::zeros(3, 3).as_mut(),
                rect_2x3.as_ref(),
                l3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_t_right_in_place(l2.as_ref(), out_2x3.as_mut(), Par::Seq, &mut ws),
            // Lower × lower mismatches
            trmm_lower_lower_into(
                out_2x2.as_mut(),
                rect_2x3.as_ref(),
                l2.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_lower_into(
                out_2x2.as_mut(),
                l2.as_ref(),
                rect_2x3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_lower_into(
                out_2x2.as_mut(),
                l2.as_ref(),
                l3.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_lower_into(
                out_2x3.as_mut(),
                l2.as_ref(),
                l2.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_lower_into(
                Mat::zeros(3, 3).as_mut(),
                l2.as_ref(),
                l2.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            trmm_lower_lower_in_place(l3.as_ref(), out_2x2.as_mut(), Par::Seq, &mut ws),
            trmm_lower_lower_in_place(l2.as_ref(), out_2x3.as_mut(), Par::Seq, &mut ws),
        ] {
            assert!(matches!(res, Err(Error::DimensionMismatch { .. })));
            assert_mat_bits_eq(out_2x3.as_ref(), saved_2x3.as_ref());
            assert_mat_bits_eq(out_2x2.as_ref(), saved_2x2.as_ref());
        }

        // 2. Non-finite lower triangle or Z entries report canonical column-major index in both
        //    column-major and row-major storage without mutating destination!
        let mut l_bad_cm = make_lower(3, f64::NAN, 5);
        // Entry (2, 1) is in the lower triangle; canonical col-major index = 1 * 3 + 2 = 5.
        l_bad_cm[(2, 1)] = f64::NEG_INFINITY;
        let l_bad_rm = l_bad_cm.to_row_major();
        let mut z_3x2 = make_dense(3, 2, 6);
        let z_3x2_saved = z_3x2.clone();
        let mut out_3x2 = Mat::from_fn(3, 2, |i, j| -5.0 - (i + j) as f64);
        let out_3x2_saved = out_3x2.clone();

        for l_bad in [l_bad_cm.as_ref(), l_bad_rm.as_ref()] {
            assert_eq!(
                trmm_lower_left_into(out_3x2.as_mut(), l_bad, z_3x2.as_ref(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput {
                    name: "l".to_owned(),
                    index: 5,
                })
            );
            assert_eq!(
                trmm_lower_left_in_place(l_bad, z_3x2.as_mut(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput {
                    name: "l".to_owned(),
                    index: 5,
                })
            );
            assert_mat_bits_eq(out_3x2.as_ref(), out_3x2_saved.as_ref());
            assert_mat_bits_eq(z_3x2.as_ref(), z_3x2_saved.as_ref());
        }

        // Non-finite entry in Z for right-transposed TRMM: Z is 2 × 3, put NaN at (0, 2) -> index = 2 * 2 + 0 = 4.
        let mut z_2x3_bad_cm = make_dense(2, 3, 7);
        z_2x3_bad_cm[(0, 2)] = f64::NAN;
        let mut z_2x3_bad_rm = z_2x3_bad_cm.to_row_major();
        let z_2x3_bad_saved = z_2x3_bad_rm.clone();
        for z_bad in [z_2x3_bad_cm.as_ref(), z_2x3_bad_rm.as_ref()] {
            assert_eq!(
                trmm_lower_t_right_into(out_2x3.as_mut(), z_bad, l3.as_ref(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput {
                    name: "z".to_owned(),
                    index: 4,
                })
            );
            assert_mat_bits_eq(out_2x3.as_ref(), saved_2x3.as_ref());
        }
        assert_eq!(
            trmm_lower_t_right_in_place(l3.as_ref(), z_2x3_bad_rm.as_mut(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "z".to_owned(),
                index: 4,
            })
        );
        assert_mat_bits_eq(z_2x3_bad_rm.as_ref(), z_2x3_bad_saved.as_ref());

        // Non-finite entry on diagonal of L2 in lower × lower: (1, 1) in 3 × 3 -> index = 1 * 3 + 1 = 4.
        let mut l2_bad = make_lower(3, f64::NAN, 8);
        l2_bad[(1, 1)] = f64::INFINITY;
        let l2_bad_saved = l2_bad.clone();
        let mut out_3x3 = Mat::from_fn(3, 3, |_, _| 9.0);
        assert_eq!(
            trmm_lower_lower_into(
                out_3x3.as_mut(),
                l3.as_ref(),
                l2_bad.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "l2".to_owned(),
                index: 4,
            })
        );
        assert_eq!(out_3x3[(0, 0)], 9.0);
        assert_eq!(
            trmm_lower_lower_in_place(l3.as_ref(), l2_bad.as_mut(), Par::Seq, &mut ws),
            Err(Error::NonFiniteInput {
                name: "l2".to_owned(),
                index: 4,
            })
        );
        assert_mat_bits_eq(l2_bad.as_ref(), l2_bad_saved.as_ref());

        // 3. Logically oversized broadcast view -> Error::InvalidInput.
        let huge_sq = MatRef::from_strided_slice(&[2.0], usize::MAX, usize::MAX, 0, 0).unwrap();
        let huge_empty_z_left = MatRef::from_col_major_slice(&[], usize::MAX, 0).unwrap();
        assert!(matches!(
            trmm_lower_left_into(
                MatMut::from_col_major_slice_mut(&mut [], usize::MAX, 0).unwrap(),
                huge_sq,
                huge_empty_z_left,
                Par::Seq,
                &mut ws
            ),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            trmm_lower_left_in_place(
                huge_sq,
                MatMut::from_col_major_slice_mut(&mut [], usize::MAX, 0).unwrap(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::InvalidInput { .. })
        ));
        let huge_empty_z_right = MatRef::from_col_major_slice(&[], 0, usize::MAX).unwrap();
        assert!(matches!(
            trmm_lower_t_right_into(
                MatMut::from_col_major_slice_mut(&mut [], 0, usize::MAX).unwrap(),
                huge_empty_z_right,
                huge_sq,
                Par::Seq,
                &mut ws
            ),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            trmm_lower_t_right_in_place(
                huge_sq,
                MatMut::from_col_major_slice_mut(&mut [], 0, usize::MAX).unwrap(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::InvalidInput { .. })
        ));
    }
}
