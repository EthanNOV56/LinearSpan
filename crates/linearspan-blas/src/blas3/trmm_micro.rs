//! Register-tiled `with_fma` base-case microkernels (`<= TRMM_NB`) for lower-triangular
//! matrix-matrix products (`L * Z`, `A * L`, and `L_1 * L_2`).
//!
//! Every routine reads strictly the lower triangle (`row >= col`) of every triangular operand,
//! leaving strict upper-triangle entries (`NaN` / `±Inf`) untouched, and executes inside
//! [`crate::blas1::with_fma`] so portable `x86_64` builds emit hardware AVX2+FMA instructions
//! instead of `libm::fma` calls.

use linearspan_core::{MatMut, MatRef};

use crate::blas1::with_fma;
use crate::products::ordinary;

/// Diagonal triangular leaf block size (`32` in release/test, `16` under Miri), an exact multiple
/// of AVX2 `MR = 8` and scalar `4 × 4` register tiles so small matrices (`d = 1..=32`) execute
/// in a single zero-workspace, zero-recursion pass with `0`-ULP oracle parity while staying
/// L1d-resident (`<= 8 KiB` packed lower factor).
#[cfg(not(miri))]
pub(super) const TRMM_NB: usize = 32;
#[cfg(miri)]
pub(super) const TRMM_NB: usize = 16;

#[inline(always)]
fn fma4_col(acc: &mut [f64; 4], lv: [f64; 4], b: f64) {
    acc[0] = lv[0].mul_add(b, acc[0]);
    acc[1] = lv[1].mul_add(b, acc[1]);
    acc[2] = lv[2].mul_add(b, acc[2]);
    acc[3] = lv[3].mul_add(b, acc[3]);
}

#[inline(always)]
fn fma8_axpy(acc: &mut [f64; 8], scale: f64, vec: &[f64; 8]) {
    for (a, &v) in acc.iter_mut().zip(vec.iter()) {
        *a = scale.mul_add(v, *a);
    }
}

/// Fast unit-stride `ordinary` check for a lower-triangular (`LOWER = true`) or full
/// (`LOWER = false`) matrix, returning `None` on general non-unit-strided views so the caller
/// uses the canonical validator.
#[inline(always)]
pub(super) fn try_ordinary_mat_inline<const LOWER: bool>(a: MatRef<'_, f64>) -> Option<bool> {
    let (m, n) = a.shape();
    if let Some((data, cs)) = a.try_strided_col_major() {
        let mut ok = true;
        for j in 0..n {
            let base = j * cs;
            let start = if LOWER { j } else { 0 };
            ok &= data[base + start..base + m]
                .iter()
                .fold(true, |acc, &v| acc & ordinary(v));
        }
        return Some(ok);
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        let mut ok = true;
        for i in 0..m {
            let base = i * rs;
            let len = if LOWER { i + 1 } else { n };
            ok &= data[base..base + len]
                .iter()
                .fold(true, |acc, &v| acc & ordinary(v));
        }
        return Some(ok);
    }
    None
}

/// Pack ONLY the lower triangle ($r \ge p$) of an `m × m` (`m <= CAP`) matrix `l` into 4-row
/// strips `l_packed[rs][p] = [L[4*rs, p], ..., L[4*rs+3, p]]` (zero-padded where `r < p` or
/// `r >= m`), strictly ignoring the strict upper triangle of `l`.
#[inline(always)]
fn pack_lower_left_strips<const CAP: usize, const STRIPS: usize>(
    l: MatRef<'_, f64>,
) -> [[[f64; 4]; CAP]; STRIPS] {
    let m = l.nrows();
    let full_strips = m / 4;
    let mut packed = [[[0.0_f64; 4]; CAP]; STRIPS];
    if let Some((data, cs)) = l.try_strided_col_major() {
        for (rs, strip) in packed[..full_strips].iter_mut().enumerate() {
            let r_base = rs * 4;
            for (p, slot) in strip[..r_base].iter_mut().enumerate() {
                let off = p * cs + r_base;
                *slot = [data[off], data[off + 1], data[off + 2], data[off + 3]];
            }
            for (d, slot) in strip[r_base..r_base + 4].iter_mut().enumerate() {
                let p = r_base + d;
                let off = p * cs + r_base;
                slot[d..4].copy_from_slice(&data[off + d..off + 4]);
            }
        }
        let r_base = full_strips * 4;
        if r_base < m {
            let r_rem = m - r_base;
            let strip = &mut packed[full_strips];
            for (p, slot) in strip[..m].iter_mut().enumerate() {
                let off = p * cs + r_base;
                for (lane, dst) in slot[..r_rem].iter_mut().enumerate() {
                    if r_base + lane >= p {
                        *dst = data[off + lane];
                    }
                }
            }
        }
        return packed;
    }
    let row_strips = m.div_ceil(4);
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

/// Pack ONLY the lower triangle ($p \ge j$) of a `k × k` (`k <= CAP`) matrix `l` into 4-column
/// strips `l_packed[cs][p] = [L[p, 4*cs], ..., L[p, 4*cs+3]]` (zero-padded where `p < j` or
/// `j >= k`), strictly ignoring the strict upper triangle of `l`.
#[inline(always)]
fn pack_lower_right_strips<const CAP: usize, const STRIPS: usize>(
    l: MatRef<'_, f64>,
) -> [[[f64; 4]; CAP]; STRIPS] {
    let k = l.nrows();
    let col_strips = k.div_ceil(4);
    let mut packed = [[[0.0_f64; 4]; CAP]; STRIPS];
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

/// Register-blocked `8 × W` (`12` YMM accumulators at `W = 6`, `0` spills) + fixed `4 × W` +
/// scalar `1..=3` tail left-lower column evaluator with zero dynamic `memcpy`.
#[inline(always)]
fn eval_left_cols_small<const W: usize, const CAP: usize, const STRIPS: usize>(
    accumulate: bool,
    m: usize,
    l_packed: &[[[f64; 4]; CAP]; STRIPS],
    z_cols: [&[f64]; W],
    mut cols: [&mut [f64]; W],
) {
    let full_strips = m / 4;
    let mut rs = 0_usize;

    // Pair adjacent 4-row strips into 8-row blocks (`2 × W` YMM accumulators), reusing each
    // loaded `zc[p]` across 8 rows simultaneously (`2x` fewer broadcasts of `Z`).
    while rs + 2 <= full_strips {
        let p_end0 = (rs + 1) * 4;
        let p_end1 = (rs + 2) * 4;
        let strip0 = &l_packed[rs];
        let strip1 = &l_packed[rs + 1];
        let mut acc0 = [[0.0_f64; 4]; W];
        let mut acc1 = [[0.0_f64; 4]; W];
        if accumulate {
            for ((a0, a1), col) in acc0.iter_mut().zip(acc1.iter_mut()).zip(cols.iter()) {
                let chunks = col.as_chunks::<4>().0;
                *a0 = chunks[rs];
                *a1 = chunks[rs + 1];
            }
        }
        for (p, (&lv0, &lv1)) in strip0[..p_end0].iter().zip(&strip1[..p_end0]).enumerate() {
            for ((a0, a1), zc) in acc0.iter_mut().zip(acc1.iter_mut()).zip(z_cols.iter()) {
                let zv = zc[p];
                fma4_col(a0, lv0, zv);
                fma4_col(a1, lv1, zv);
            }
        }
        for (off, &lv1) in strip1[p_end0..p_end1].iter().enumerate() {
            let p = p_end0 + off;
            for (a1, zc) in acc1.iter_mut().zip(z_cols.iter()) {
                fma4_col(a1, lv1, zc[p]);
            }
        }
        for ((col, a0), a1) in cols.iter_mut().zip(acc0.iter()).zip(acc1.iter()) {
            let chunks = col.as_chunks_mut::<4>().0;
            chunks[rs] = *a0;
            chunks[rs + 1] = *a1;
        }
        rs += 2;
    }

    if rs < full_strips {
        let p_end = (rs + 1) * 4;
        let strip = &l_packed[rs];
        let mut acc = [[0.0_f64; 4]; W];
        if accumulate {
            for (a, col) in acc.iter_mut().zip(cols.iter()) {
                *a = col.as_chunks::<4>().0[rs];
            }
        }
        for (p, &lv) in strip[..p_end].iter().enumerate() {
            for (a, zc) in acc.iter_mut().zip(z_cols.iter()) {
                fma4_col(a, lv, zc[p]);
            }
        }
        for (col, a) in cols.iter_mut().zip(acc.iter()) {
            col.as_chunks_mut::<4>().0[rs] = *a;
        }
    }

    let r_base = full_strips * 4;
    if r_base < m {
        let r_rem = m - r_base;
        let strip = &l_packed[full_strips];
        let mut acc = [[0.0_f64; 4]; W];
        if accumulate {
            for (a, col) in acc.iter_mut().zip(cols.iter()) {
                for (dst, &src) in a[..r_rem].iter_mut().zip(&col[r_base..r_base + r_rem]) {
                    *dst = src;
                }
            }
        }
        for (p, &lv) in strip[..m].iter().enumerate() {
            for (a, zc) in acc.iter_mut().zip(z_cols.iter()) {
                fma4_col(a, lv, zc[p]);
            }
        }
        for (col, a) in cols.iter_mut().zip(acc.iter()) {
            for (dst, &src) in col[r_base..r_base + r_rem].iter_mut().zip(&a[..r_rem]) {
                *dst = src;
            }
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

#[inline(always)]
fn trmm_lower_left_acc_body<const CAP: usize, const STRIPS: usize>(
    accumulate: bool,
    mut out: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
) {
    let (m, n) = out.shape();
    if out.is_col_major()
        && let Some((z_data, z_cs)) = z.try_strided_col_major()
    {
        let l_packed = pack_lower_left_strips::<CAP, STRIPS>(l);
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
        let l_packed = pack_lower_left_strips::<CAP, STRIPS>(l);
        let full_strips = m / 4;
        for (rs, strip) in l_packed[..full_strips].iter().enumerate() {
            let r_base = rs * 4;
            if let Some(rows) = out.row_slices_4_mut(r_base, 0, n) {
                axpy_strips_8wide(accumulate, rows, r_base + 4, |p| strip[p], z_data, z_rs, 0);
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

    for j in 0..n {
        for i in 0..m {
            let mut sum = if accumulate { out[(i, j)] } else { 0.0 };
            for p in 0..=i {
                sum = l[(i, p)].mul_add(z[(p, j)], sum);
            }
            out[(i, j)] = sum;
        }
    }
}

#[inline(never)]
fn trmm_left_acc_16_fma(
    accumulate: bool,
    out: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
) {
    with_fma(
        #[inline(always)]
        || trmm_lower_left_acc_body::<16, 4>(accumulate, out, l, z),
    );
}

#[inline(never)]
fn trmm_left_acc_32_fma(
    accumulate: bool,
    out: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
) {
    with_fma(
        #[inline(always)]
        || trmm_lower_left_acc_body::<TRMM_NB, { TRMM_NB / 4 }>(accumulate, out, l, z),
    );
}

#[inline(never)]
fn trmm_left_ip_16_fma(l: MatRef<'_, f64>, z: MatMut<'_, f64>) {
    with_fma(
        #[inline(always)]
        || trmm_lower_left_in_place_body::<16, 4>(l, z),
    );
}

#[inline(never)]
fn trmm_left_ip_32_fma(l: MatRef<'_, f64>, z: MatMut<'_, f64>) {
    with_fma(
        #[inline(always)]
        || trmm_lower_left_in_place_body::<TRMM_NB, { TRMM_NB / 4 }>(l, z),
    );
}

/// Fused check + compute for small `m <= TRMM_NB` out-of-place `out <- L * Z`.
/// Returns `false` without mutating `out` if any entry is non-ordinary or non-unit-strided.
pub(super) fn try_trmm_lower_left_small_checked(
    out: &mut MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
) -> bool {
    let ok = with_fma(
        #[inline(always)]
        || {
            try_ordinary_mat_inline::<true>(l) == Some(true)
                && try_ordinary_mat_inline::<false>(z) == Some(true)
        },
    );
    if !ok {
        return false;
    }
    if crate::simd::try_trmm_lower_left_leaf_avx512(false, out, l, z) {
        return true;
    }
    if out.nrows() <= 16 {
        trmm_left_acc_16_fma(false, out.reborrow_mut(), l, z);
    } else {
        trmm_left_acc_32_fma(false, out.reborrow_mut(), l, z);
    }
    true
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
    if m <= TRMM_NB && crate::simd::try_trmm_lower_left_leaf_avx512(accumulate, &mut out, l, z) {
        return;
    }
    if m <= 16 {
        trmm_left_acc_16_fma(accumulate, out, l, z);
    } else if m <= TRMM_NB {
        trmm_left_acc_32_fma(accumulate, out, l, z);
    } else {
        with_fma(
            #[inline(always)]
            || {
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
}

#[inline(always)]
fn trmm_lower_left_in_place_body<const CAP: usize, const STRIPS: usize>(
    l: MatRef<'_, f64>,
    mut z: MatMut<'_, f64>,
) {
    let (m, n) = z.shape();
    if z.is_col_major() {
        let l_packed = pack_lower_left_strips::<CAP, STRIPS>(l);
        let mut j0 = 0_usize;
        let mut orig6 = [[0.0_f64; CAP]; 6];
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
        let mut orig4 = [[0.0_f64; CAP]; 4];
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
        let mut orig1 = [0.0_f64; CAP];
        for j in j0..n {
            if let Some(col) = z.col_slice_mut(0, j, m) {
                orig1[..m].copy_from_slice(col);
                eval_left_cols_small(false, m, &l_packed, [&orig1[..m]], [col]);
            }
        }
        return;
    }

    if z.is_row_major() {
        let l_packed = pack_lower_left_strips::<CAP, STRIPS>(l);
        let full_strips = m / 4;
        let mut orig = [[0.0_f64; 8]; CAP];
        let mut c0 = 0_usize;
        while c0 < n {
            let cb = (n - c0).min(8);
            for (i, row_buf) in orig[..m].iter_mut().enumerate() {
                if let Some(src) = z.row_slice_mut(i, c0, cb) {
                    row_buf[..cb].copy_from_slice(src);
                }
                if cb < 8 {
                    row_buf[cb..].fill(0.0);
                }
            }
            let orig_flat = orig.as_flattened();
            for (rs, strip) in l_packed[..full_strips].iter().enumerate() {
                let r_base = rs * 4;
                if let Some(rows) = z.row_slices_4_mut(r_base, c0, cb) {
                    axpy_strips_8wide(false, rows, r_base + 4, |p| strip[p], orig_flat, 8, 0);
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
                        orig_flat,
                        8,
                        0,
                    );
                }
            }
            c0 += cb;
        }
        return;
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
}

/// Fused check + compute for small `m <= TRMM_NB` in-place `Z <- L * Z`.
/// Returns `false` without mutating `z` if any entry is non-ordinary or non-unit-strided.
pub(super) fn try_trmm_lower_left_small_in_place_checked(
    l: MatRef<'_, f64>,
    z: &mut MatMut<'_, f64>,
) -> bool {
    let ok = with_fma(
        #[inline(always)]
        || {
            try_ordinary_mat_inline::<true>(l) == Some(true)
                && try_ordinary_mat_inline::<false>(z.as_ref()) == Some(true)
        },
    );
    if !ok {
        return false;
    }
    if crate::simd::try_trmm_lower_left_in_place_leaf_avx512(l, z) {
        return true;
    }
    if z.nrows() <= 16 {
        trmm_left_ip_16_fma(l, z.reborrow_mut());
    } else {
        trmm_left_ip_32_fma(l, z.reborrow_mut());
    }
    true
}

/// Unblocked in-place left lower-triangular product $Z \leftarrow L Z$, staging `<= TRMM_NB`
/// strips on the stack (or traversing rows bottom-to-top) and ignoring the strict upper of `l`.
pub(super) fn trmm_lower_left_unblocked_in_place(l: MatRef<'_, f64>, mut z: MatMut<'_, f64>) {
    let (m, n) = z.shape();
    if m == 0 || n == 0 {
        return;
    }
    if m <= TRMM_NB && crate::simd::try_trmm_lower_left_in_place_leaf_avx512(l, &mut z) {
        return;
    }
    if m <= 16 {
        trmm_left_ip_16_fma(l, z);
    } else if m <= TRMM_NB {
        trmm_left_ip_32_fma(l, z);
    } else {
        with_fma(
            #[inline(always)]
            || {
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
}

#[inline(always)]
fn trmm_lower_right_acc_body<const CAP: usize, const STRIPS: usize>(
    accumulate: bool,
    mut out: MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    l: MatRef<'_, f64>,
) {
    let (m, k) = out.shape();
    if out.is_col_major()
        && let Some((a_data, a_cs)) = a.try_strided_col_major()
    {
        let l_packed = pack_lower_right_strips::<CAP, STRIPS>(l);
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

    if out.is_row_major()
        && let Some((a_data, a_rs)) = a.try_strided_row_major()
    {
        let l_packed = pack_lower_right_strips::<CAP, STRIPS>(l);
        let col_strips = k.div_ceil(4);
        for i in 0..m {
            let a_row = &a_data[i * a_rs..i * a_rs + k];
            if let Some(out_row) = out.row_slice_mut(i, 0, k) {
                for (cs, strip) in l_packed[..col_strips].iter().enumerate() {
                    let j_base = cs * 4;
                    let j_rem = (k - j_base).min(4);
                    let mut acc = [0.0_f64; 4];
                    if accumulate {
                        for (dst, &src) in acc[..j_rem]
                            .iter_mut()
                            .zip(&out_row[j_base..j_base + j_rem])
                        {
                            *dst = src;
                        }
                    }
                    for (off, &lv) in strip[j_base..k].iter().enumerate() {
                        fma4_col(&mut acc, lv, a_row[j_base + off]);
                    }
                    for (dst, &src) in out_row[j_base..j_base + j_rem]
                        .iter_mut()
                        .zip(&acc[..j_rem])
                    {
                        *dst = src;
                    }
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
            if k <= 16 {
                trmm_lower_right_acc_body::<16, 4>(accumulate, out, a, l);
            } else if k <= TRMM_NB {
                trmm_lower_right_acc_body::<TRMM_NB, { TRMM_NB / 4 }>(accumulate, out, a, l);
            } else {
                for j in 0..k {
                    for i in 0..m {
                        let mut sum = if accumulate { out[(i, j)] } else { 0.0 };
                        for p in j..k {
                            sum = a[(i, p)].mul_add(l[(p, j)], sum);
                        }
                        out[(i, j)] = sum;
                    }
                }
            }
        },
    );
}

/// Core `4 × 4` YMM register-tiled `n × n` (`n <= CAP`) lower × lower product exploiting
/// BOTH triangles, reading strictly `i >= j` from `l1` and `l2` and returning column-major
/// `[col][row]` storage with `0.0` in the strict upper triangle.
#[inline(always)]
fn eval_lower_lower_small_cols<const CAP: usize, const STRIPS: usize>(
    n: usize,
    l1: MatRef<'_, f64>,
    l2: MatRef<'_, f64>,
) -> [[f64; CAP]; CAP] {
    let l1_packed = pack_lower_left_strips::<CAP, STRIPS>(l1);
    let mut l2_cols = [[0.0_f64; CAP]; CAP];
    if let Some((data, cs)) = l2.try_strided_col_major() {
        for (j, col) in l2_cols[..n].iter_mut().enumerate() {
            col[j..n].copy_from_slice(&data[j * cs + j..j * cs + n]);
        }
    } else {
        for (j, col) in l2_cols[..n].iter_mut().enumerate() {
            for (off, slot) in col[j..n].iter_mut().enumerate() {
                *slot = l2[(j + off, j)];
            }
        }
    }

    let mut out_cols = [[0.0_f64; CAP]; CAP];
    let full_row_strips = n / 4;
    let full_col_strips = n / 4;

    for cs in 0..full_col_strips {
        let j_base = cs * 4;
        if let Some(z_cols) = l2_cols[j_base..].first_chunk::<4>()
            && let Some(cols) = out_cols[j_base..].first_chunk_mut::<4>()
        {
            for (rs_off, strip) in l1_packed[cs..full_row_strips].iter().enumerate() {
                let rs = cs + rs_off;
                let r_end = (rs + 1) * 4;
                let mut acc = [[0.0_f64; 4]; 4];
                for (off, &lv) in strip[j_base..r_end].iter().enumerate() {
                    let p = j_base + off;
                    for (a, zc) in acc.iter_mut().zip(z_cols.iter()) {
                        fma4_col(a, lv, zc[p]);
                    }
                }
                for (col, a) in cols.iter_mut().zip(acc.iter()) {
                    col.as_chunks_mut::<4>().0[rs] = *a;
                }
            }
            let r_base = full_row_strips * 4;
            if r_base < n {
                let r_rem = n - r_base;
                let strip = &l1_packed[full_row_strips];
                let mut acc = [[0.0_f64; 4]; 4];
                for (off, &lv) in strip[j_base..n].iter().enumerate() {
                    let p = j_base + off;
                    for (a, zc) in acc.iter_mut().zip(z_cols.iter()) {
                        fma4_col(a, lv, zc[p]);
                    }
                }
                for (col, a) in cols.iter_mut().zip(acc.iter()) {
                    for (dst, &src) in col[r_base..r_base + r_rem].iter_mut().zip(&a[..r_rem]) {
                        *dst = src;
                    }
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
        let r_base = full_row_strips * 4;
        let r_rem = n - r_base;
        let strip = &l1_packed[cs];
        let mut acc0 = [0.0_f64; 4];
        for (off, &lv) in strip[j..n].iter().enumerate() {
            fma4_col(&mut acc0, lv, zc[j + off]);
        }
        for (dst, &src) in col[r_base..r_base + r_rem].iter_mut().zip(&acc0[..r_rem]) {
            *dst = src;
        }
        col[r_base..j].fill(0.0);
    }

    out_cols
}

#[inline(always)]
fn store_small_square_cols<const CAP: usize>(
    mut dst: MatMut<'_, f64>,
    n: usize,
    cols: &[[f64; CAP]; CAP],
) {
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

/// Fused single-`with_fma` check + compute for small `n <= TRMM_NB` lower × lower product.
/// Returns `false` without mutating `out` if any entry is non-ordinary or non-unit-strided.
pub(super) fn try_trmm_lower_lower_small_checked(
    out: &mut MatMut<'_, f64>,
    l1: MatRef<'_, f64>,
    l2: MatRef<'_, f64>,
    same_l: bool,
) -> bool {
    let n = out.nrows();
    with_fma(
        #[inline(always)]
        || {
            if try_ordinary_mat_inline::<true>(l1) != Some(true)
                || (!same_l && try_ordinary_mat_inline::<true>(l2) != Some(true))
            {
                return false;
            }
            if n <= 16 {
                let cols = eval_lower_lower_small_cols::<16, 4>(n, l1, l2);
                store_small_square_cols(out.reborrow_mut(), n, &cols);
            } else {
                let cols = eval_lower_lower_small_cols::<TRMM_NB, { TRMM_NB / 4 }>(n, l1, l2);
                store_small_square_cols(out.reborrow_mut(), n, &cols);
            }
            true
        },
    )
}

/// Fused single-`with_fma` check + compute for small `n <= TRMM_NB` in-place `L2 <- L1 * L2`.
/// Returns `false` without mutating `l2` if any entry is non-ordinary or non-unit-strided.
pub(super) fn try_trmm_lower_lower_small_in_place_checked(
    l1: MatRef<'_, f64>,
    l2: &mut MatMut<'_, f64>,
) -> bool {
    let n = l2.nrows();
    with_fma(
        #[inline(always)]
        || {
            if try_ordinary_mat_inline::<true>(l1) != Some(true)
                || try_ordinary_mat_inline::<true>(l2.as_ref()) != Some(true)
            {
                return false;
            }
            if n <= 16 {
                let cols = eval_lower_lower_small_cols::<16, 4>(n, l1, l2.as_ref());
                store_small_square_cols(l2.reborrow_mut(), n, &cols);
            } else {
                let cols =
                    eval_lower_lower_small_cols::<TRMM_NB, { TRMM_NB / 4 }>(n, l1, l2.as_ref());
                store_small_square_cols(l2.reborrow_mut(), n, &cols);
            }
            true
        },
    )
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
            if n <= 16 {
                let cols = eval_lower_lower_small_cols::<16, 4>(n, l1, l2);
                store_small_square_cols(out, n, &cols);
                return;
            }
            if n <= TRMM_NB {
                let cols = eval_lower_lower_small_cols::<TRMM_NB, { TRMM_NB / 4 }>(n, l1, l2);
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
            if n <= 16 {
                let cols = eval_lower_lower_small_cols::<16, 4>(n, l1, l2.as_ref());
                store_small_square_cols(l2, n, &cols);
            } else {
                let cols =
                    eval_lower_lower_small_cols::<TRMM_NB, { TRMM_NB / 4 }>(n, l1, l2.as_ref());
                store_small_square_cols(l2, n, &cols);
            }
        },
    );
}
