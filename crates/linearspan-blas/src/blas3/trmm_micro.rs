//! Register-tiled `with_fma` base-case microkernels (`<= TRMM_NB = 16`) for lower-triangular
//! matrix-matrix products (`L * Z`, `A * L`, and `L_1 * L_2`).
//!
//! Every routine reads strictly the lower triangle (`row >= col`) of every triangular operand,
//! leaving strict upper-triangle entries (`NaN` / `±Inf`) untouched, and executes inside
//! [`crate::blas1::with_fma`] so portable `x86_64` builds emit hardware AVX2+FMA instructions
//! instead of `libm::fma` calls.

use linearspan_core::{MatMut, MatRef};

use crate::blas1::with_fma;

/// Diagonal triangular leaf block size (`16`), an exact multiple of AVX2 `MR = 8` and scalar
/// `4 × 4` register tiles so off-diagonal panels hit zero-remainder SIMD tiles while diagonal
/// `16 × 16` blocks (`2 KiB`) stay in L1d and skip all strict-upper `4 × 4` sub-tiles.
pub(super) const TRMM_NB: usize = 16;

/// Number of 4-lane vector strips in [`TRMM_NB`].
const NB_STRIPS: usize = TRMM_NB / 4;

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
pub(super) fn trmm_lower_left_unblocked_acc(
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
                    while j0 + 6 <= n
                        && let Some(cols) = out.col_slices_6_mut(0, j0, m)
                    {
                        let z_cols = [
                            &z_data[j0 * z_cs..j0 * z_cs + m],
                            &z_data[(j0 + 1) * z_cs..(j0 + 1) * z_cs + m],
                            &z_data[(j0 + 2) * z_cs..(j0 + 2) * z_cs + m],
                            &z_data[(j0 + 3) * z_cs..(j0 + 3) * z_cs + m],
                            &z_data[(j0 + 4) * z_cs..(j0 + 4) * z_cs + m],
                            &z_data[(j0 + 5) * z_cs..(j0 + 5) * z_cs + m],
                        ];
                        eval_left_cols_small(accumulate, m, &l_packed, z_cols, cols);
                        j0 += 6;
                    }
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
pub(super) fn trmm_lower_left_unblocked_in_place(l: MatRef<'_, f64>, mut z: MatMut<'_, f64>) {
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
                    let mut orig6 = [[0.0_f64; TRMM_NB]; 6];
                    while j0 + 6 <= n
                        && let Some(mut cols) = z.col_slices_6_mut(0, j0, m)
                    {
                        for (buf, col) in orig6.iter_mut().zip(cols.iter_mut()) {
                            buf[..m].copy_from_slice(col);
                        }
                        let z_cols = [
                            &orig6[0][..m],
                            &orig6[1][..m],
                            &orig6[2][..m],
                            &orig6[3][..m],
                            &orig6[4][..m],
                            &orig6[5][..m],
                        ];
                        eval_left_cols_small(false, m, &l_packed, z_cols, cols);
                        j0 += 6;
                    }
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
                    let mut c0 = 0_usize;
                    while c0 + 8 <= n {
                        for i in 0..m {
                            let row_buf = &mut orig[i * 8..(i + 1) * 8];
                            if let Some(src) = z.row_slice_mut(i, c0, 8) {
                                row_buf.copy_from_slice(src);
                            }
                        }
                        for (rs, strip) in l_packed[..full_strips].iter().enumerate() {
                            let r_base = rs * 4;
                            if let Some(rows) = z.row_slices_4_mut(r_base, c0, 8) {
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
                            if let Some(row_dst) = z.row_slice_mut(i, c0, 8) {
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
                        c0 += 8;
                    }
                    if c0 < n {
                        let cb = n - c0;
                        for i in 0..m {
                            let row_buf = &mut orig[i * 8..(i + 1) * 8];
                            if let Some(src) = z.row_slice_mut(i, c0, cb) {
                                row_buf[..cb].copy_from_slice(src);
                            }
                            row_buf[cb..].fill(0.0);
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
pub(super) fn trmm_lower_right_unblocked_acc(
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
pub(super) fn trmm_lower_lower_unblocked_into(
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
pub(super) fn trmm_lower_lower_unblocked_in_place(l1: MatRef<'_, f64>, l2: MatMut<'_, f64>) {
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
