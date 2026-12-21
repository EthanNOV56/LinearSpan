//! Register-tiled `with_fma` base-case microkernels for Level-3 BLAS triangular matrix equation
//! solves (`trsm_*_in_place`):
//!
//! - `8`-column (`2 × __m256d`) and `4`-column (`1 × __m256d`) left lower and left upper diagonal
//!   block solvers (`m <= TRSM_NB`), packing ONLY active triangle entries onto the stack once per
//!   panel (`100%` unread-triangle `NaN` isolation) and dividing directly by `diag` (`0`-ULP
//!   subnormal and extreme-scale parity with [`crate::blas2::trsv_lower_validated`] and
//!   [`crate::blas2::trsv_upper_validated`]).
//! - Right transposed-lower panel solver (`n <= TRSM_PANEL_MAX = 64`), combining the `8 × 6`
//!   AVX2 microkernel ([`crate::simd::try_trsm_panel`]) with an `8`-row × `4`-column register
//!   strip finisher and 4-row-unrolled row-major finisher (`0` workspace bytes, `0`-ULP ordered
//!   subtraction parity).

use linearspan_core::{MatMut, MatRef, Result};

use crate::blas1::with_fma;
use crate::blas2::{trsv_lower_validated, trsv_upper_validated};
use crate::simd::TRSM_PANEL_MAX;

/// Diagonal panel block size for left-side blocked BLAS-3 triangular solves (`trsm_*`).
#[cfg(not(miri))]
pub(super) const TRSM_NB: usize = 32;
#[cfg(miri)]
pub(super) const TRSM_NB: usize = 16;

/// Leaf panel width for recursive column-major right-side triangular solves (`X L^T = B` and
/// `X U = B`). Chosen as `48 = 2 * lcm(MR=8, NR=6) <= TRSM_PANEL_MAX (64)` so interior leaves
/// execute `100%` inside the `8 × 6` AVX2 microkernel with zero column remainder and zero scratch.
#[cfg(not(miri))]
pub(super) const RIGHT_PANEL_LEAF: usize = 48;
#[cfg(miri)]
pub(super) const RIGHT_PANEL_LEAF: usize = 16;

/// Direct zero-workspace cutoff for `trsm_lower_t_right_in_place`.
#[cfg(not(miri))]
pub(super) const RIGHT_DIRECT_MAX: usize = TRSM_PANEL_MAX;
#[cfg(miri)]
pub(super) const RIGHT_DIRECT_MAX: usize = 16;

#[inline(always)]
fn load_rhs_strip<const W: usize>(
    tile: &mut [[f64; W]; TRSM_NB],
    b: &MatMut<'_, f64>,
    m: usize,
    j0: usize,
    cols: usize,
) {
    let b_ref = b.as_ref();
    if let Some((data, cs)) = b_ref.try_strided_col_major() {
        let col_slices: [&[f64]; W] = core::array::from_fn(|lane| {
            let j = j0 + lane.min(cols - 1);
            &data[j * cs..j * cs + m]
        });
        for (i, row) in tile[..m].iter_mut().enumerate() {
            *row = core::array::from_fn(|lane| col_slices[lane][i]);
        }
        return;
    }
    if let Some((data, rs)) = b_ref.try_strided_row_major() {
        for (i, dst_row) in tile[..m].iter_mut().enumerate() {
            let src = &data[i * rs + j0..i * rs + j0 + cols];
            dst_row[..cols].copy_from_slice(src);
            if cols < W {
                let fill = src[cols - 1];
                dst_row[cols..].fill(fill);
            }
        }
        return;
    }
    for (i, dst_row) in tile[..m].iter_mut().enumerate() {
        for (lane, slot) in dst_row.iter_mut().enumerate() {
            let j = j0 + lane.min(cols - 1);
            *slot = b_ref[(i, j)];
        }
    }
}

#[inline(always)]
fn store_rhs_strip<const W: usize>(
    tile: &[[f64; W]; TRSM_NB],
    b: &mut MatMut<'_, f64>,
    m: usize,
    j0: usize,
    cols: usize,
) {
    if b.is_col_major() {
        let mut all_ok = true;
        for lane in 0..cols {
            if let Some(col_dst) = b.col_slice_mut(0, j0 + lane, m) {
                for (dst, row) in col_dst.iter_mut().zip(&tile[..m]) {
                    *dst = row[lane];
                }
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return;
        }
    }
    if b.is_row_major() {
        let mut all_ok = true;
        for (i, row) in tile[..m].iter().enumerate() {
            if let Some(row_dst) = b.row_slice_mut(i, j0, cols) {
                row_dst.copy_from_slice(&row[..cols]);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            return;
        }
    }
    for lane in 0..cols {
        let j = j0 + lane;
        for (i, row) in tile[..m].iter().enumerate() {
            b[(i, j)] = row[lane];
        }
    }
}

#[inline(always)]
fn masked_neg_fma(x: f64, c: f64, y: f64) -> f64 {
    let mask = u64::MAX.wrapping_mul(u64::from(x == 0.0));
    let z = (-x).mul_add(c, y);
    f64::from_bits((mask & y.to_bits()) | (!mask & z.to_bits()))
}

#[inline(always)]
fn forward_step_4<const W: usize, const K: usize>(
    reg: &mut [[f64; W]; 4],
    unit_diag: bool,
    diag: f64,
    sub_col: [f64; 3],
) -> bool {
    if !unit_diag {
        for x in &mut reg[K] {
            *x /= diag;
        }
    }
    let xk = reg[K];
    let all_nz = xk.iter().fold(true, |nz, &v| nz & (v != 0.0));
    if all_nz {
        for (off, row_dst) in reg.iter_mut().skip(K + 1).enumerate() {
            let c = sub_col[off];
            for (y, &xv) in row_dst.iter_mut().zip(xk.iter()) {
                *y = (-xv).mul_add(c, *y);
            }
        }
    } else {
        for (off, row_dst) in reg.iter_mut().skip(K + 1).enumerate() {
            let c = sub_col[off];
            for (y, &xv) in row_dst.iter_mut().zip(xk.iter()) {
                *y = masked_neg_fma(xv, c, *y);
            }
        }
    }
    all_nz
}

/// Left-looking `4 × W` register-resident forward substitution (`8` independent YMM accumulators
/// when `W = 8`), keeping each 4-row output block in registers across all `0..i` prior rows and
/// storing each solved row once (`0`-ULP identical to `compact::forward` and `blas2::solve_columns`).
#[inline(always)]
fn forward_strip<const W: usize>(
    m: usize,
    unit_diag: bool,
    l_diag: &[f64; TRSM_NB],
    l_sub: &[f64; TRSM_NB * TRSM_NB],
    tile: &mut [[f64; W]; TRSM_NB],
) {
    let b = &mut tile[..m];
    let lead = m % 4;
    let mut nz_mask = 0_u64;
    for i in 0..lead {
        if !unit_diag {
            let d = l_diag[i];
            for x in &mut b[i] {
                *x /= d;
            }
        }
        let xi = b[i];
        if xi.iter().fold(true, |nz, &v| nz & (v != 0.0)) {
            nz_mask |= 1_u64 << i;
        }
        let col = &l_sub[i * TRSM_NB..];
        for (k, row_k) in b.iter_mut().enumerate().take(lead).skip(i + 1) {
            let c = col[k];
            for (yk, &xv) in row_k.iter_mut().zip(xi.iter()) {
                if xv != 0.0 {
                    *yk = (-xv).mul_add(c, *yk);
                }
            }
        }
    }
    for i in (lead..m).step_by(4) {
        let (prev, rest) = b.split_at_mut(i);
        let mut reg = [rest[0], rest[1], rest[2], rest[3]];
        let prefix_mask = (1_u64 << i) - 1;
        if (nz_mask & prefix_mask) == prefix_mask {
            for (p, row) in prev.iter().enumerate() {
                let col = &l_sub[p * TRSM_NB + i..p * TRSM_NB + i + 4];
                for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                    for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                        *yk = (-xv).mul_add(ck, *yk);
                    }
                }
            }
        } else {
            for (p, row) in prev.iter().enumerate() {
                let col = &l_sub[p * TRSM_NB + i..p * TRSM_NB + i + 4];
                if (nz_mask & (1_u64 << p)) != 0 {
                    for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                        for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                            *yk = (-xv).mul_add(ck, *yk);
                        }
                    }
                } else {
                    for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                        for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                            *yk = masked_neg_fma(xv, ck, *yk);
                        }
                    }
                }
            }
        }
        let c0 = &l_sub[i * TRSM_NB + i + 1..i * TRSM_NB + i + 4];
        if forward_step_4::<W, 0>(&mut reg, unit_diag, l_diag[i], [c0[0], c0[1], c0[2]]) {
            nz_mask |= 1_u64 << i;
        }
        let c1 = &l_sub[(i + 1) * TRSM_NB + i + 2..(i + 1) * TRSM_NB + i + 4];
        if forward_step_4::<W, 1>(&mut reg, unit_diag, l_diag[i + 1], [c1[0], c1[1], 0.0]) {
            nz_mask |= 1_u64 << (i + 1);
        }
        let c2 = l_sub[(i + 2) * TRSM_NB + i + 3];
        if forward_step_4::<W, 2>(&mut reg, unit_diag, l_diag[i + 2], [c2, 0.0, 0.0]) {
            nz_mask |= 1_u64 << (i + 2);
        }
        if forward_step_4::<W, 3>(&mut reg, unit_diag, l_diag[i + 3], [0.0; 3]) {
            nz_mask |= 1_u64 << (i + 3);
        }
        rest[..4].copy_from_slice(&reg);
    }
}

/// Solve a diagonal lower-triangular block $L X = B$ (`m = l.nrows() <= TRSM_NB`) in place,
/// reading strictly `i > p` (and `i == p` only when `!unit_diag`).
pub(super) fn trsm_lower_diag_in_place(
    l: MatRef<'_, f64>,
    unit_diag: bool,
    mut b: MatMut<'_, f64>,
) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if n == 1
        && b.is_col_major()
        && let Some(col) = b.col_slice_mut(0, 0, m)
    {
        return trsv_lower_validated(l, unit_diag, col);
    }

    let mut l_diag = [1.0_f64; TRSM_NB];
    if !unit_diag {
        for (i, slot) in l_diag[..m].iter_mut().enumerate() {
            *slot = l[(i, i)];
        }
    }
    let mut l_sub = [0.0_f64; TRSM_NB * TRSM_NB];
    for p in 0..m {
        let base = p * TRSM_NB;
        for k in (p + 1)..m {
            l_sub[base + k] = l[(k, p)];
        }
    }

    with_fma(
        #[inline(always)]
        || {
            let mut tile8 = [[0.0_f64; 8]; TRSM_NB];
            let mut j0 = 0_usize;
            while j0 + 4 < n {
                let cols = (n - j0).min(8);
                load_rhs_strip::<8>(&mut tile8, &b, m, j0, cols);
                forward_strip::<8>(m, unit_diag, &l_diag, &l_sub, &mut tile8);
                store_rhs_strip::<8>(&tile8, &mut b, m, j0, cols);
                j0 += cols;
            }
            if j0 < n {
                let cols = n - j0;
                let mut tile4 = [[0.0_f64; 4]; TRSM_NB];
                load_rhs_strip::<4>(&mut tile4, &b, m, j0, cols);
                forward_strip::<4>(m, unit_diag, &l_diag, &l_sub, &mut tile4);
                store_rhs_strip::<4>(&tile4, &mut b, m, j0, cols);
            }
        },
    );
    Ok(())
}

#[inline(always)]
fn backward_step_4<const W: usize, const K: usize>(
    reg: &mut [[f64; W]; 4],
    diag: f64,
    sup_col: [f64; 3],
) -> bool {
    for x in &mut reg[K] {
        *x /= diag;
    }
    let xk = reg[K];
    let all_nz = xk.iter().fold(true, |nz, &v| nz & (v != 0.0));
    if all_nz {
        for (r, row_dst) in reg.iter_mut().take(K).enumerate() {
            let c = sup_col[r];
            for (y, &xv) in row_dst.iter_mut().zip(xk.iter()) {
                *y = (-xv).mul_add(c, *y);
            }
        }
    } else {
        for (r, row_dst) in reg.iter_mut().take(K).enumerate() {
            let c = sup_col[r];
            for (y, &xv) in row_dst.iter_mut().zip(xk.iter()) {
                *y = masked_neg_fma(xv, c, *y);
            }
        }
    }
    all_nz
}

/// Left-looking `4 × W` register-resident backward substitution for column-major `U`.
#[inline(always)]
fn backward_strip_col_axpy<const W: usize>(
    m: usize,
    u_diag: &[f64; TRSM_NB],
    u_sup_col: &[f64; TRSM_NB * TRSM_NB],
    tile: &mut [[f64; W]; TRSM_NB],
) {
    let b = &mut tile[..m];
    let tail_start = m - (m % 4);
    let mut nz_mask = 0_u64;
    for i in (tail_start..m).rev() {
        let d = u_diag[i];
        for x in &mut b[i] {
            *x /= d;
        }
        let xi = b[i];
        if xi.iter().fold(true, |nz, &v| nz & (v != 0.0)) {
            nz_mask |= 1_u64 << i;
        }
        let col = &u_sup_col[i * TRSM_NB..];
        for (k, row_k) in b.iter_mut().enumerate().take(i).skip(tail_start) {
            let c = col[k];
            for (yk, &xv) in row_k.iter_mut().zip(xi.iter()) {
                if xv != 0.0 {
                    *yk = (-xv).mul_add(c, *yk);
                }
            }
        }
    }
    let full_mask = if m == 64 { u64::MAX } else { (1_u64 << m) - 1 };
    let mut i = tail_start;
    while i >= 4 {
        i -= 4;
        let (head, solved) = b.split_at_mut(i + 4);
        let target = &mut head[i..i + 4];
        let mut reg = [target[0], target[1], target[2], target[3]];
        let suffix_mask = full_mask & !((1_u64 << (i + 4)) - 1);
        if (nz_mask & suffix_mask) == suffix_mask {
            for (off, row) in solved.iter().rev().enumerate() {
                let p = m - 1 - off;
                let col = &u_sup_col[p * TRSM_NB + i..p * TRSM_NB + i + 4];
                for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                    for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                        *yk = (-xv).mul_add(ck, *yk);
                    }
                }
            }
        } else {
            for (off, row) in solved.iter().rev().enumerate() {
                let p = m - 1 - off;
                let col = &u_sup_col[p * TRSM_NB + i..p * TRSM_NB + i + 4];
                if (nz_mask & (1_u64 << p)) != 0 {
                    for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                        for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                            *yk = (-xv).mul_add(ck, *yk);
                        }
                    }
                } else {
                    for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                        for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                            *yk = masked_neg_fma(xv, ck, *yk);
                        }
                    }
                }
            }
        }
        let c3 = &u_sup_col[(i + 3) * TRSM_NB + i..(i + 3) * TRSM_NB + i + 3];
        if backward_step_4::<W, 3>(&mut reg, u_diag[i + 3], [c3[0], c3[1], c3[2]]) {
            nz_mask |= 1_u64 << (i + 3);
        }
        let c2 = &u_sup_col[(i + 2) * TRSM_NB + i..(i + 2) * TRSM_NB + i + 2];
        if backward_step_4::<W, 2>(&mut reg, u_diag[i + 2], [c2[0], c2[1], 0.0]) {
            nz_mask |= 1_u64 << (i + 2);
        }
        let c1 = u_sup_col[(i + 1) * TRSM_NB + i];
        if backward_step_4::<W, 1>(&mut reg, u_diag[i + 1], [c1, 0.0, 0.0]) {
            nz_mask |= 1_u64 << (i + 1);
        }
        if backward_step_4::<W, 0>(&mut reg, u_diag[i], [0.0; 3]) {
            nz_mask |= 1_u64 << i;
        }
        target.copy_from_slice(&reg);
    }
}

/// Match `trsv_upper_validated` (row-major) and `compact::backward` 4-way dot reduction tree
/// `((s0 + s1) + (s2 + s3)) + rem` across `W` columns simultaneously (`0`-ULP identical).
#[inline(always)]
fn backward_strip_row_dot4<const W: usize>(
    m: usize,
    u_diag: &[f64; TRSM_NB],
    u_sup_row: &[f64; TRSM_NB * TRSM_NB],
    tile: &mut [[f64; W]; TRSM_NB],
) {
    for i in (0..m).rev() {
        let (head, rest) = tile[..m].split_at_mut(i + 1);
        let x = &mut head[i];
        let coeff = &u_sup_row[i * TRSM_NB + (i + 1)..i * TRSM_NB + m];
        let mut sums = [[0.0_f64; W]; 4];
        let (blocks, tail) = rest.as_chunks::<4>();
        let (cs_blocks, cs_rem) = coeff.as_chunks::<4>();
        for (blk, cs) in blocks.iter().zip(cs_blocks) {
            for t in 0..4 {
                let c = cs[t];
                for (acc, &xv) in sums[t].iter_mut().zip(blk[t].iter()) {
                    *acc = c.mul_add(xv, *acc);
                }
            }
        }
        let mut rem = [0.0_f64; W];
        for (row, &c) in tail.iter().zip(cs_rem) {
            for (acc, &xv) in rem.iter_mut().zip(row.iter()) {
                *acc = c.mul_add(xv, *acc);
            }
        }
        let diag = u_diag[i];
        for lane in 0..W {
            let sum =
                ((sums[0][lane] + sums[1][lane]) + (sums[2][lane] + sums[3][lane])) + rem[lane];
            x[lane] = (x[lane] - sum) / diag;
        }
    }
}

/// Solve a diagonal upper-triangular block $U X = B$ (`m = u.nrows() <= TRSM_NB`) in place,
/// reading strictly `i <= j` and matching [`trsv_upper_validated`] bit-for-bit across layouts.
pub(super) fn trsm_upper_diag_in_place(u: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let m = b.nrows();
    let n = b.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if n == 1
        && b.is_col_major()
        && let Some(col) = b.col_slice_mut(0, 0, m)
    {
        return trsv_upper_validated(u, col);
    }

    let mut u_diag = [1.0_f64; TRSM_NB];
    for (i, slot) in u_diag[..m].iter_mut().enumerate() {
        *slot = u[(i, i)];
    }

    let use_col_axpy = u.try_strided_col_major().is_some();
    let mut u_sup = [0.0_f64; TRSM_NB * TRSM_NB];
    if use_col_axpy {
        for j in 0..m {
            let base = j * TRSM_NB;
            for i in 0..j {
                u_sup[base + i] = u[(i, j)];
            }
        }
    } else {
        for i in 0..m {
            let base = i * TRSM_NB;
            for j in (i + 1)..m {
                u_sup[base + j] = u[(i, j)];
            }
        }
    }

    with_fma(
        #[inline(always)]
        || {
            let mut tile8 = [[0.0_f64; 8]; TRSM_NB];
            let mut j0 = 0_usize;
            while j0 + 4 < n {
                let cols = (n - j0).min(8);
                load_rhs_strip::<8>(&mut tile8, &b, m, j0, cols);
                if use_col_axpy {
                    backward_strip_col_axpy::<8>(m, &u_diag, &u_sup, &mut tile8);
                } else {
                    backward_strip_row_dot4::<8>(m, &u_diag, &u_sup, &mut tile8);
                }
                store_rhs_strip::<8>(&tile8, &mut b, m, j0, cols);
                j0 += cols;
            }
            if j0 < n {
                let cols = n - j0;
                let mut tile4 = [[0.0_f64; 4]; TRSM_NB];
                load_rhs_strip::<4>(&mut tile4, &b, m, j0, cols);
                if use_col_axpy {
                    backward_strip_col_axpy::<4>(m, &u_diag, &u_sup, &mut tile4);
                } else {
                    backward_strip_row_dot4::<4>(m, &u_diag, &u_sup, &mut tile4);
                }
                store_rhs_strip::<4>(&tile4, &mut b, m, j0, cols);
            }
        },
    );
    Ok(())
}

/// Scalar reference finisher for $X L^\top = B$ starting from `(rows, cols)`, executing inside
/// [`with_fma`] in strictly increasing `p = 0..j` subtraction order followed by `/ l[(j, j)]`.
#[inline]
pub(super) fn solve_right_panel_fringe(
    l: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    (rows, cols): (usize, usize),
) {
    let m = b.nrows();
    let k = b.ncols();
    if m == 0 || k == 0 {
        return;
    }
    with_fma(
        #[inline(always)]
        || {
            for j in 0..k {
                let first = if j < cols { rows } else { 0 };
                if first >= m {
                    continue;
                }
                let diag = l[(j, j)];
                for i in first..m {
                    let mut x = b[(i, j)];
                    for p in 0..j {
                        x = (-l[(j, p)]).mul_add(b[(i, p)], x);
                    }
                    b[(i, j)] = x / diag;
                }
            }
        },
    );
}

#[inline(always)]
fn solve_right_col_strip_8x<const W: usize>(
    prior_data: &[f64],
    prior_ld: usize,
    j0: usize,
    vec_rows: usize,
    neg_l: &[[f64; TRSM_PANEL_MAX]; 4],
    diag: &[f64; 4],
    cur_cols: [&mut [f64]; W],
) {
    for i0 in (0..vec_rows).step_by(8) {
        let mut acc = [[0.0_f64; 8]; W];
        for (a, col) in acc.iter_mut().zip(cur_cols.iter()) {
            a.copy_from_slice(&col[i0..i0 + 8]);
        }
        for p in 0..j0 {
            if let Some(xp) = prior_data[p * prior_ld + i0..].first_chunk::<8>() {
                for (c, a) in acc.iter_mut().enumerate() {
                    let coeff = neg_l[c][p];
                    for (slot, &xv) in a.iter_mut().zip(xp.iter()) {
                        *slot = coeff.mul_add(xv, *slot);
                    }
                }
            }
        }
        for c in 0..W {
            let d = diag[c];
            for slot in &mut acc[c] {
                *slot /= d;
            }
            cur_cols[c][i0..i0 + 8].copy_from_slice(&acc[c]);
            let solved = acc[c];
            for (off, a2) in acc[(c + 1)..W].iter_mut().enumerate() {
                let coeff = neg_l[c + 1 + off][j0 + c];
                for (slot, &sv) in a2.iter_mut().zip(solved.iter()) {
                    *slot = coeff.mul_add(sv, *slot);
                }
            }
        }
    }
}

/// Direct scratch-free right-side transposed lower solve $X L^\top = B$ (`b.ncols() <= 64`),
/// strictly ignoring the strict upper triangle of `l` and matching ordered subtractions `0`-ULP.
pub(super) fn solve_right_lower_t_panel(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<()> {
    let m = b.nrows();
    let k = b.ncols();
    if m == 0 || k == 0 {
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let (mut rows, mut cols) = crate::simd::try_trsm_panel(l, b.reborrow_mut())?;
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let (mut rows, mut cols) = (0_usize, 0_usize);

    // Vectorize remaining column-major strips (either the `k % 6` right fringe after AVX2
    // `try_trsm_panel` or the full `0..k` matrix on non-AVX2 / `--no-default-features` builds)
    // in 8-row × up-to-4-column register tiles before finishing `< 8` bottom rows.
    let vec_rows = if cols > 0 { rows } else { (m / 8) * 8 };
    if vec_rows > 0 && cols < k && b.is_col_major() {
        let mut advanced_all = true;
        with_fma(
            #[inline(always)]
            || {
                let mut j0 = cols;
                let mut neg_l = [[0.0_f64; TRSM_PANEL_MAX]; 4];
                let mut diag = [1.0_f64; 4];
                while j0 < k {
                    let w = (k - j0).min(4);
                    for c in 0..w {
                        let j = j0 + c;
                        for (p, slot) in neg_l[c][..j].iter_mut().enumerate() {
                            *slot = -l[(j, p)];
                        }
                        diag[c] = l[(j, j)];
                    }
                    let Ok((prior, mut cur)) = b.reborrow_mut().split_at_col_mut(j0) else {
                        advanced_all = false;
                        break;
                    };
                    let (prior_data, prior_ld) = if j0 == 0 {
                        (&[][..], 0)
                    } else if let Some(pair) = prior.as_ref().try_strided_col_major() {
                        pair
                    } else {
                        advanced_all = false;
                        break;
                    };
                    match w {
                        4 => {
                            if let Some(c4) = cur.col_slices_4_mut(0, 0, vec_rows) {
                                solve_right_col_strip_8x::<4>(
                                    prior_data, prior_ld, j0, vec_rows, &neg_l, &diag, c4,
                                );
                            } else {
                                advanced_all = false;
                                break;
                            }
                        }
                        3 => {
                            let Ok((mut c01_mat, mut c2_mat)) = cur.split_at_col_mut(2) else {
                                advanced_all = false;
                                break;
                            };
                            let Ok((mut c0_mat, mut c1_mat)) =
                                c01_mat.reborrow_mut().split_at_col_mut(1)
                            else {
                                advanced_all = false;
                                break;
                            };
                            if let (Some(s0), Some(s1), Some(s2)) = (
                                c0_mat.col_slice_mut(0, 0, vec_rows),
                                c1_mat.col_slice_mut(0, 0, vec_rows),
                                c2_mat.col_slice_mut(0, 0, vec_rows),
                            ) {
                                solve_right_col_strip_8x::<3>(
                                    prior_data,
                                    prior_ld,
                                    j0,
                                    vec_rows,
                                    &neg_l,
                                    &diag,
                                    [s0, s1, s2],
                                );
                            } else {
                                advanced_all = false;
                                break;
                            }
                        }
                        2 => {
                            let Ok((mut c0_mat, mut c1_mat)) = cur.split_at_col_mut(1) else {
                                advanced_all = false;
                                break;
                            };
                            if let (Some(s0), Some(s1)) = (
                                c0_mat.col_slice_mut(0, 0, vec_rows),
                                c1_mat.col_slice_mut(0, 0, vec_rows),
                            ) {
                                solve_right_col_strip_8x::<2>(
                                    prior_data,
                                    prior_ld,
                                    j0,
                                    vec_rows,
                                    &neg_l,
                                    &diag,
                                    [s0, s1],
                                );
                            } else {
                                advanced_all = false;
                                break;
                            }
                        }
                        _ => {
                            if let Some(s0) = cur.col_slice_mut(0, 0, vec_rows) {
                                solve_right_col_strip_8x::<1>(
                                    prior_data,
                                    prior_ld,
                                    j0,
                                    vec_rows,
                                    &neg_l,
                                    &diag,
                                    [s0],
                                );
                            } else {
                                advanced_all = false;
                                break;
                            }
                        }
                    }
                    j0 += w;
                }
            },
        );
        if advanced_all {
            rows = vec_rows;
            cols = k;
        }
    } else if rows == 0 && cols == 0 && b.is_row_major() {
        // Row-major `b` (`m × k`, `k <= 64`): pack `-L`'s lower triangle once onto the stack
        // and solve 4 contiguous rows simultaneously in registers (`0`-ULP identical).
        let mut neg_l = [0.0_f64; TRSM_PANEL_MAX * TRSM_PANEL_MAX];
        let mut diag = [1.0_f64; TRSM_PANEL_MAX];
        for j in 0..k {
            let base = j * TRSM_PANEL_MAX;
            for p in 0..j {
                neg_l[base + p] = -l[(j, p)];
            }
            diag[j] = l[(j, j)];
        }
        let mut row_done = 0_usize;
        with_fma(
            #[inline(always)]
            || {
                while row_done + 4 <= m {
                    if let Some(r4) = b.row_slices_4_mut(row_done, 0, k) {
                        for j in 0..k {
                            let coeffs = &neg_l[j * TRSM_PANEL_MAX..j * TRSM_PANEL_MAX + j];
                            let mut x0 = r4[0][j];
                            let mut x1 = r4[1][j];
                            let mut x2 = r4[2][j];
                            let mut x3 = r4[3][j];
                            for (p, &c) in coeffs.iter().enumerate() {
                                x0 = c.mul_add(r4[0][p], x0);
                                x1 = c.mul_add(r4[1][p], x1);
                                x2 = c.mul_add(r4[2][p], x2);
                                x3 = c.mul_add(r4[3][p], x3);
                            }
                            let d = diag[j];
                            r4[0][j] = x0 / d;
                            r4[1][j] = x1 / d;
                            r4[2][j] = x2 / d;
                            r4[3][j] = x3 / d;
                        }
                        row_done += 4;
                    } else {
                        break;
                    }
                }
                while row_done < m {
                    if let Some(r1) = b.row_slice_mut(row_done, 0, k) {
                        for j in 0..k {
                            let coeffs = &neg_l[j * TRSM_PANEL_MAX..j * TRSM_PANEL_MAX + j];
                            let mut x0 = r1[j];
                            for (p, &c) in coeffs.iter().enumerate() {
                                x0 = c.mul_add(r1[p], x0);
                            }
                            r1[j] = x0 / diag[j];
                        }
                        row_done += 1;
                    } else {
                        break;
                    }
                }
            },
        );
        rows = row_done;
        cols = k;
    }

    if rows < m || cols < k {
        solve_right_panel_fringe(l, b, (rows, cols));
    }
    Ok(())
}
