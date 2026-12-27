//! Register-tiled `with_fma` base-case microkernels for Level-3 BLAS triangular matrix equation
//! solves (`trsm_*_in_place`):
//!
//! - `8`-column (`2 × __m256d`) and `4`-column (`1 × __m256d`) left lower and left upper diagonal
//!   block solvers (`m <= TRSM_NB`), reading strided column-major / row-major triangular factors
//!   directly without `8 KiB` stack zeroing (`100%` unread-triangle `NaN` isolation) and dividing
//!   directly by `diag` (`0`-ULP subnormal and extreme-scale parity with
//!   [`crate::blas2::trsv_lower_validated`] and [`crate::blas2::trsv_upper_validated`]).
//! - Right transposed-lower panel solver (`n <= TRSM_PANEL_MAX = 64`), combining the `8 × 6`
//!   AVX2 microkernel ([`crate::simd::try_trsm_panel`]) with `8`-row and `4`-row × `4`-column
//!   register strip finishers and direct/tiered row-major finishers (`0` workspace bytes, `0`-ULP
//!   ordered subtraction parity).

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

/// Transpose `8` contiguous column-major slices of length `m` into row-major `[f64; 8]` tile rows
/// in `4 × 8` chunks without out-of-line `core::array::from_fn` overhead.
#[inline(always)]
fn pack_cols8_to_tile(tile8: &mut [[f64; 8]], cols: [&[f64]; 8]) {
    let m = tile8.len();
    let [c0, c1, c2, c3, c4, c5, c6, c7] = cols.map(|s| &s[..m]);
    let [q0, q1, q2, q3, q4, q5, q6, q7] =
        [c0, c1, c2, c3, c4, c5, c6, c7].map(|s| s.as_chunks::<4>().0);
    let (tile_blocks, tile_rem) = tile8.as_chunks_mut::<4>();
    for ((((((((dst4, a0), a1), a2), a3), a4), a5), a6), a7) in tile_blocks
        .iter_mut()
        .zip(q0)
        .zip(q1)
        .zip(q2)
        .zip(q3)
        .zip(q4)
        .zip(q5)
        .zip(q6)
        .zip(q7)
    {
        for r in 0..4 {
            dst4[r] = [a0[r], a1[r], a2[r], a3[r], a4[r], a5[r], a6[r], a7[r]];
        }
    }
    let tail_off = tile_blocks.len() * 4;
    for (r, row) in tile_rem.iter_mut().enumerate() {
        let i = tail_off + r;
        *row = [c0[i], c1[i], c2[i], c3[i], c4[i], c5[i], c6[i], c7[i]];
    }
}

/// Write an `m × 8` tile back into `8` contiguous column-major columns of `b` starting at `j0`
/// using two `col_slices_4_mut` calls and `4 × 4` chunked stores (zero `subcols_mut`/`Result`
/// overhead).
#[inline(always)]
fn unpack_tile8_to_cols(tile8: &[[f64; 8]], b: &mut MatMut<'_, f64>, j0: usize) -> bool {
    let m = tile8.len();
    let (src_blocks, src_rem) = tile8.as_chunks::<4>();
    let tail_off = src_blocks.len() * 4;
    let Some([lo0, lo1, lo2, lo3]) = b.col_slices_4_mut(0, j0, m) else {
        return false;
    };
    for ((((s4, x0), x1), x2), x3) in src_blocks
        .iter()
        .zip(lo0.as_chunks_mut::<4>().0)
        .zip(lo1.as_chunks_mut::<4>().0)
        .zip(lo2.as_chunks_mut::<4>().0)
        .zip(lo3.as_chunks_mut::<4>().0)
    {
        *x0 = [s4[0][0], s4[1][0], s4[2][0], s4[3][0]];
        *x1 = [s4[0][1], s4[1][1], s4[2][1], s4[3][1]];
        *x2 = [s4[0][2], s4[1][2], s4[2][2], s4[3][2]];
        *x3 = [s4[0][3], s4[1][3], s4[2][3], s4[3][3]];
    }
    for (r, row) in src_rem.iter().enumerate() {
        let idx = tail_off + r;
        lo0[idx] = row[0];
        lo1[idx] = row[1];
        lo2[idx] = row[2];
        lo3[idx] = row[3];
    }
    let Some([hi0, hi1, hi2, hi3]) = b.col_slices_4_mut(0, j0 + 4, m) else {
        return false;
    };
    for ((((s4, x4), x5), x6), x7) in src_blocks
        .iter()
        .zip(hi0.as_chunks_mut::<4>().0)
        .zip(hi1.as_chunks_mut::<4>().0)
        .zip(hi2.as_chunks_mut::<4>().0)
        .zip(hi3.as_chunks_mut::<4>().0)
    {
        *x4 = [s4[0][4], s4[1][4], s4[2][4], s4[3][4]];
        *x5 = [s4[0][5], s4[1][5], s4[2][5], s4[3][5]];
        *x6 = [s4[0][6], s4[1][6], s4[2][6], s4[3][6]];
        *x7 = [s4[0][7], s4[1][7], s4[2][7], s4[3][7]];
    }
    for (r, row) in src_rem.iter().enumerate() {
        let idx = tail_off + r;
        hi0[idx] = row[4];
        hi1[idx] = row[5];
        hi2[idx] = row[6];
        hi3[idx] = row[7];
    }
    true
}

/// Transpose `4` contiguous column-major slices of length `m` into row-major `[f64; 4]` tile rows
/// in `4 × 4` chunks without out-of-line `core::array::from_fn` overhead.
#[inline(always)]
fn pack_cols4_to_tile(tile4: &mut [[f64; 4]], cols: [&[f64]; 4]) {
    let m = tile4.len();
    let [c0, c1, c2, c3] = cols.map(|s| &s[..m]);
    let [q0, q1, q2, q3] = [c0, c1, c2, c3].map(|s| s.as_chunks::<4>().0);
    let (tile_blocks, tile_rem) = tile4.as_chunks_mut::<4>();
    for ((((dst4, a0), a1), a2), a3) in tile_blocks.iter_mut().zip(q0).zip(q1).zip(q2).zip(q3) {
        for r in 0..4 {
            dst4[r] = [a0[r], a1[r], a2[r], a3[r]];
        }
    }
    let tail_off = tile_blocks.len() * 4;
    for (r, row) in tile_rem.iter_mut().enumerate() {
        let i = tail_off + r;
        *row = [c0[i], c1[i], c2[i], c3[i]];
    }
}

/// Write an `m × 4` tile back into `4` contiguous column-major columns of `b` starting at `j0`
/// using one `col_slices_4_mut` call and `4 × 4` chunked stores.
#[inline(always)]
fn unpack_tile4_to_cols(tile4: &[[f64; 4]], b: &mut MatMut<'_, f64>, j0: usize) -> bool {
    let m = tile4.len();
    let Some([c0, c1, c2, c3]) = b.col_slices_4_mut(0, j0, m) else {
        return false;
    };
    let (src_blocks, src_rem) = tile4.as_chunks::<4>();
    for ((((s4, x0), x1), x2), x3) in src_blocks
        .iter()
        .zip(c0.as_chunks_mut::<4>().0)
        .zip(c1.as_chunks_mut::<4>().0)
        .zip(c2.as_chunks_mut::<4>().0)
        .zip(c3.as_chunks_mut::<4>().0)
    {
        *x0 = [s4[0][0], s4[1][0], s4[2][0], s4[3][0]];
        *x1 = [s4[0][1], s4[1][1], s4[2][1], s4[3][1]];
        *x2 = [s4[0][2], s4[1][2], s4[2][2], s4[3][2]];
        *x3 = [s4[0][3], s4[1][3], s4[2][3], s4[3][3]];
    }
    let tail_off = src_blocks.len() * 4;
    for (r, row) in src_rem.iter().enumerate() {
        let idx = tail_off + r;
        c0[idx] = row[0];
        c1[idx] = row[1];
        c2[idx] = row[2];
        c3[idx] = row[3];
    }
    true
}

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
        let mut col_bases = [0_usize; W];
        for (lane, base) in col_bases.iter_mut().enumerate() {
            *base = (j0 + lane.min(cols - 1)) * cs;
        }
        for (i, row) in tile[..m].iter_mut().enumerate() {
            for (slot, &base) in row.iter_mut().zip(&col_bases) {
                *slot = data[base + i];
            }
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
fn forward_step_col_4<const W: usize, const K: usize>(
    reg: &mut [[f64; W]; 4],
    unit_diag: bool,
    diag: f64,
    l_col_sub: &[f64],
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
            let c = l_col_sub[off];
            for (y, &xv) in row_dst.iter_mut().zip(&xk) {
                *y = (-xv).mul_add(c, *y);
            }
        }
    } else {
        for (off, row_dst) in reg.iter_mut().skip(K + 1).enumerate() {
            let c = l_col_sub[off];
            for (y, &xv) in row_dst.iter_mut().zip(&xk) {
                *y = masked_neg_fma(xv, c, *y);
            }
        }
    }
    all_nz
}

/// Left-looking `4 × W` register-resident forward substitution reading `l` directly from
/// strided column-major storage (`0` `8 KiB` `l_sub` zeroing, skips leading common zero rows
/// while preserving `-0.0 / diag`, `0`-ULP identical to `compact::forward` and `trsv_lower`).
#[inline(always)]
fn forward_strip_direct<const W: usize>(
    m: usize,
    unit_diag: bool,
    l_data: &[f64],
    ldl: usize,
    tile: &mut [[f64; W]; TRSM_NB],
) {
    let mut first = 0_usize;
    if !tile[0].iter().fold(false, |any, &x| any | (x != 0.0)) {
        for (i, row) in tile[..m].iter_mut().enumerate() {
            if row.iter().fold(false, |any, &x| any | (x != 0.0)) {
                break;
            }
            if !unit_diag {
                let d = l_data[i * ldl + i];
                for x in row {
                    *x /= d;
                }
            }
            first += 1;
        }
        if first == m {
            return;
        }
    }
    let b = &mut tile[first..m];
    let l_data = &l_data[first * (ldl + 1)..];
    let rem_m = b.len();
    let lead = rem_m % 4;
    let mut nz_mask = 0_u64;
    for i in 0..lead {
        if !unit_diag {
            let d = l_data[i * ldl + i];
            for x in &mut b[i] {
                *x /= d;
            }
        }
        let xi = b[i];
        if xi.iter().fold(true, |nz, &v| nz & (v != 0.0)) {
            nz_mask |= 1_u64 << i;
        }
        let col = &l_data[i * ldl..i * ldl + lead];
        for (k, row_k) in b.iter_mut().enumerate().take(lead).skip(i + 1) {
            let c = col[k];
            for (yk, &xv) in row_k.iter_mut().zip(&xi) {
                if xv != 0.0 {
                    *yk = (-xv).mul_add(c, *yk);
                }
            }
        }
    }
    for i in (lead..rem_m).step_by(4) {
        let (prev, rest) = b.split_at_mut(i);
        let mut reg = [rest[0], rest[1], rest[2], rest[3]];
        let prefix_mask = (1_u64 << i) - 1;
        if (nz_mask & prefix_mask) == prefix_mask {
            for (p, row) in prev.iter().enumerate() {
                let col = &l_data[p * ldl + i..p * ldl + i + 4];
                for (rk, &ck) in reg.iter_mut().zip(col) {
                    for (yk, &xv) in rk.iter_mut().zip(row) {
                        *yk = (-xv).mul_add(ck, *yk);
                    }
                }
            }
        } else {
            for (p, row) in prev.iter().enumerate() {
                let col = &l_data[p * ldl + i..p * ldl + i + 4];
                if (nz_mask & (1_u64 << p)) != 0 {
                    for (rk, &ck) in reg.iter_mut().zip(col) {
                        for (yk, &xv) in rk.iter_mut().zip(row) {
                            *yk = (-xv).mul_add(ck, *yk);
                        }
                    }
                } else {
                    for (rk, &ck) in reg.iter_mut().zip(col) {
                        for (yk, &xv) in rk.iter_mut().zip(row) {
                            *yk = masked_neg_fma(xv, ck, *yk);
                        }
                    }
                }
            }
        }
        let d0 = if unit_diag { 1.0 } else { l_data[i * ldl + i] };
        if forward_step_col_4::<W, 0>(
            &mut reg,
            unit_diag,
            d0,
            &l_data[i * ldl + i + 1..i * ldl + i + 4],
        ) {
            nz_mask |= 1_u64 << i;
        }
        let i1 = i + 1;
        let d1 = if unit_diag {
            1.0
        } else {
            l_data[i1 * ldl + i1]
        };
        if forward_step_col_4::<W, 1>(
            &mut reg,
            unit_diag,
            d1,
            &l_data[i1 * ldl + i1 + 1..i1 * ldl + i + 4],
        ) {
            nz_mask |= 1_u64 << i1;
        }
        let i2 = i + 2;
        let d2 = if unit_diag {
            1.0
        } else {
            l_data[i2 * ldl + i2]
        };
        if forward_step_col_4::<W, 2>(
            &mut reg,
            unit_diag,
            d2,
            &l_data[i2 * ldl + i + 3..i2 * ldl + i + 4],
        ) {
            nz_mask |= 1_u64 << i2;
        }
        let i3 = i + 3;
        let d3 = if unit_diag {
            1.0
        } else {
            l_data[i3 * ldl + i3]
        };
        if forward_step_col_4::<W, 3>(&mut reg, unit_diag, d3, &[]) {
            nz_mask |= 1_u64 << i3;
        }
        rest[..4].copy_from_slice(&reg);
    }
}

/// Zero-closure strip solver interface so every instantiation inside `with_fma` stays
/// strictly `#[inline(always)]` under the enclosing `#[target_feature(enable = "avx2,fma")]`.
trait StripSolver {
    fn solve<const W: usize>(&self, tile: &mut [[f64; W]; TRSM_NB]);
}

struct ForwardDirect<'a> {
    m: usize,
    unit_diag: bool,
    l_data: &'a [f64],
    ldl: usize,
}

impl StripSolver for ForwardDirect<'_> {
    #[inline(always)]
    fn solve<const W: usize>(&self, tile: &mut [[f64; W]; TRSM_NB]) {
        forward_strip_direct::<W>(self.m, self.unit_diag, self.l_data, self.ldl, tile);
    }
}

struct BackwardColDirect<'a> {
    m: usize,
    u_data: &'a [f64],
    ldu: usize,
}

impl StripSolver for BackwardColDirect<'_> {
    #[inline(always)]
    fn solve<const W: usize>(&self, tile: &mut [[f64; W]; TRSM_NB]) {
        backward_strip_col_axpy_direct::<W>(self.m, self.u_data, self.ldu, tile);
    }
}

struct BackwardRowDirect<'a> {
    m: usize,
    u_data: &'a [f64],
    ldu: usize,
}

impl StripSolver for BackwardRowDirect<'_> {
    #[inline(always)]
    fn solve<const W: usize>(&self, tile: &mut [[f64; W]; TRSM_NB]) {
        backward_strip_row_dot4_direct::<W>(self.m, self.u_data, self.ldu, tile);
    }
}

/// Run a `StripSolver` (`W = 8` for wide strips, `W = 4` for tails) across all columns of `b`,
/// using fast 4×4 chunked column pack/unpack when `b` is unit-stride column-major.
/// Keeps a single `W = 8` and single `W = 4` `solver.solve` instantiation inside `with_fma`
/// so codegen stays compact and register-allocated without stack spills.
#[inline(always)]
fn sweep_rhs_strips<S: StripSolver>(b: &mut MatMut<'_, f64>, solver: &S) {
    let (m, n) = b.shape();
    let fast_col = b.is_col_major() && (m <= 1 || b.row_stride() == 1);
    let b_cs = b.col_stride();
    let mut j0 = 0_usize;
    if n > 4 {
        let mut tile8 = [[0.0_f64; 8]; TRSM_NB];
        while j0 + 4 < n {
            let cols = (n - j0).min(8);
            if fast_col && cols == 8 {
                let bs = b.as_ref().as_storage_slice();
                pack_cols8_to_tile(
                    &mut tile8[..m],
                    [
                        &bs[j0 * b_cs..][..m],
                        &bs[(j0 + 1) * b_cs..][..m],
                        &bs[(j0 + 2) * b_cs..][..m],
                        &bs[(j0 + 3) * b_cs..][..m],
                        &bs[(j0 + 4) * b_cs..][..m],
                        &bs[(j0 + 5) * b_cs..][..m],
                        &bs[(j0 + 6) * b_cs..][..m],
                        &bs[(j0 + 7) * b_cs..][..m],
                    ],
                );
            } else {
                load_rhs_strip::<8>(&mut tile8, b, m, j0, cols);
            }
            solver.solve::<8>(&mut tile8);
            if !(fast_col && cols == 8 && unpack_tile8_to_cols(&tile8[..m], b, j0)) {
                store_rhs_strip::<8>(&tile8, b, m, j0, cols);
            }
            j0 += cols;
        }
    }
    if j0 < n {
        let cols = n - j0;
        let mut tile4 = [[0.0_f64; 4]; TRSM_NB];
        if fast_col && cols == 4 {
            let bs = b.as_ref().as_storage_slice();
            pack_cols4_to_tile(
                &mut tile4[..m],
                [
                    &bs[j0 * b_cs..][..m],
                    &bs[(j0 + 1) * b_cs..][..m],
                    &bs[(j0 + 2) * b_cs..][..m],
                    &bs[(j0 + 3) * b_cs..][..m],
                ],
            );
        } else {
            load_rhs_strip::<4>(&mut tile4, b, m, j0, cols);
        }
        solver.solve::<4>(&mut tile4);
        if !(fast_col && cols == 4 && unpack_tile4_to_cols(&tile4[..m], b, j0)) {
            store_rhs_strip::<4>(&tile4, b, m, j0, cols);
        }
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
    let zmm_done = crate::simd::try_trsm_lower_diag_avx512(l, unit_diag, &mut b);
    if zmm_done == n {
        return Ok(());
    }
    if zmm_done > 0 {
        b = b.split_at_col_mut(zmm_done)?.1;
    }

    if let Some((l_data, ldl)) = l.try_strided_col_major() {
        let solver = ForwardDirect {
            m,
            unit_diag,
            l_data,
            ldl,
        };
        with_fma(
            #[inline(always)]
            || sweep_rhs_strips(&mut b, &solver),
        );
        return Ok(());
    }

    let mut l_sub = [0.0_f64; TRSM_NB * TRSM_NB];
    for p in 0..m {
        let base = p * TRSM_NB;
        if !unit_diag {
            l_sub[base + p] = l[(p, p)];
        }
        for k in (p + 1)..m {
            l_sub[base + k] = l[(k, p)];
        }
    }

    let solver = ForwardDirect {
        m,
        unit_diag,
        l_data: &l_sub,
        ldl: TRSM_NB,
    };
    with_fma(
        #[inline(always)]
        || sweep_rhs_strips(&mut b, &solver),
    );
    Ok(())
}

#[inline(always)]
fn backward_step_4<const W: usize, const K: usize>(
    reg: &mut [[f64; W]; 4],
    diag: f64,
    sup_col: &[f64],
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

/// Left-looking `4 × W` register-resident backward substitution reading strided column-major `U`
/// directly (`0` `8 KiB` `u_sup` stack zeroing, `0`-ULP identical to `trsv_upper_validated`).
#[inline(always)]
fn backward_strip_col_axpy_direct<const W: usize>(
    m: usize,
    u_data: &[f64],
    ldu: usize,
    tile: &mut [[f64; W]; TRSM_NB],
) {
    let b = &mut tile[..m];
    let tail_start = m - (m % 4);
    let mut nz_mask = 0_u64;
    for i in (tail_start..m).rev() {
        let d = u_data[i * ldu + i];
        for x in &mut b[i] {
            *x /= d;
        }
        let xi = b[i];
        if xi.iter().fold(true, |nz, &v| nz & (v != 0.0)) {
            nz_mask |= 1_u64 << i;
        }
        let col = &u_data[i * ldu..i * ldu + i];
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
                let col = &u_data[p * ldu + i..p * ldu + i + 4];
                for (rk, &ck) in reg.iter_mut().zip(col.iter()) {
                    for (yk, &xv) in rk.iter_mut().zip(row.iter()) {
                        *yk = (-xv).mul_add(ck, *yk);
                    }
                }
            }
        } else {
            for (off, row) in solved.iter().rev().enumerate() {
                let p = m - 1 - off;
                let col = &u_data[p * ldu + i..p * ldu + i + 4];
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
        let i3 = i + 3;
        if backward_step_4::<W, 3>(
            &mut reg,
            u_data[i3 * ldu + i3],
            &u_data[i3 * ldu + i..i3 * ldu + i3],
        ) {
            nz_mask |= 1_u64 << i3;
        }
        let i2 = i + 2;
        if backward_step_4::<W, 2>(
            &mut reg,
            u_data[i2 * ldu + i2],
            &u_data[i2 * ldu + i..i2 * ldu + i2],
        ) {
            nz_mask |= 1_u64 << i2;
        }
        let i1 = i + 1;
        if backward_step_4::<W, 1>(
            &mut reg,
            u_data[i1 * ldu + i1],
            &u_data[i1 * ldu + i..i1 * ldu + i1],
        ) {
            nz_mask |= 1_u64 << i1;
        }
        if backward_step_4::<W, 0>(&mut reg, u_data[i * ldu + i], &[]) {
            nz_mask |= 1_u64 << i;
        }
        target.copy_from_slice(&reg);
    }
}

/// Match `trsv_upper_validated` (row-major) and `compact::backward` 4-way dot reduction tree
/// `((s0 + s1) + (s2 + s3)) + rem` across `W` columns simultaneously, reading strided row-major
/// `U` (including column-major `L.transpose()`) directly (`0` `8 KiB` `u_sup` stack zeroing,
/// `0`-ULP identical).
#[inline(always)]
fn backward_strip_row_dot4_direct<const W: usize>(
    m: usize,
    u_data: &[f64],
    ldu: usize,
    tile: &mut [[f64; W]; TRSM_NB],
) {
    for i in (0..m).rev() {
        let (head, rest) = tile[..m].split_at_mut(i + 1);
        let x = &mut head[i];
        let diag = u_data[i * ldu + i];
        let coeff = &u_data[i * ldu + (i + 1)..i * ldu + m];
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
    let zmm_done = crate::simd::try_trsm_upper_diag_avx512(u, &mut b);
    if zmm_done == n {
        return Ok(());
    }
    if zmm_done > 0 {
        b = b.split_at_col_mut(zmm_done)?.1;
    }

    if let Some((u_data, ldu)) = u.try_strided_col_major() {
        let solver = BackwardColDirect { m, u_data, ldu };
        with_fma(
            #[inline(always)]
            || sweep_rhs_strips(&mut b, &solver),
        );
        return Ok(());
    }

    if let Some((u_data, ldu)) = u.try_strided_row_major() {
        let solver = BackwardRowDirect { m, u_data, ldu };
        with_fma(
            #[inline(always)]
            || sweep_rhs_strips(&mut b, &solver),
        );
        return Ok(());
    }

    let mut u_sup = [0.0_f64; TRSM_NB * TRSM_NB];
    for i in 0..m {
        let base = i * TRSM_NB;
        for j in i..m {
            u_sup[base + j] = u[(i, j)];
        }
    }

    let solver = BackwardRowDirect {
        m,
        u_data: &u_sup,
        ldu: TRSM_NB,
    };
    with_fma(
        #[inline(always)]
        || sweep_rhs_strips(&mut b, &solver),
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
fn solve_right_col_strip<const R: usize, const W: usize>(
    prior_data: &[f64],
    prior_ld: usize,
    j0: usize,
    (row_start, row_end): (usize, usize),
    neg_l: &[[f64; TRSM_PANEL_MAX]; 4],
    diag: &[f64; 4],
    cur_cols: [&mut [f64]; W],
) {
    for i0 in (row_start..row_end).step_by(R) {
        let local = i0 - row_start;
        let mut acc = [[0.0_f64; R]; W];
        for (a, col) in acc.iter_mut().zip(cur_cols.iter()) {
            a.copy_from_slice(&col[local..local + R]);
        }
        for p in 0..j0 {
            if let Some(xp) = prior_data[p * prior_ld + i0..].first_chunk::<R>() {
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
            cur_cols[c][local..local + R].copy_from_slice(&acc[c]);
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

#[inline(always)]
fn sweep_right_col_strips<const R: usize>(
    l: MatRef<'_, f64>,
    b: &mut MatMut<'_, f64>,
    row_start: usize,
    row_end: usize,
    col_start: usize,
) -> bool {
    let k = b.ncols();
    let len = row_end - row_start;
    let mut j0 = col_start;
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
            return false;
        };
        let (prior_data, prior_ld) = if j0 == 0 {
            (&[][..], 0)
        } else if let Some(pair) = prior.as_ref().try_strided_col_major() {
            pair
        } else {
            return false;
        };
        match w {
            4 => {
                let Some(c4) = cur.col_slices_4_mut(row_start, 0, len) else {
                    return false;
                };
                solve_right_col_strip::<R, 4>(
                    prior_data,
                    prior_ld,
                    j0,
                    (row_start, row_end),
                    &neg_l,
                    &diag,
                    c4,
                );
            }
            3 => {
                let Ok((mut c01, mut c2)) = cur.split_at_col_mut(2) else {
                    return false;
                };
                let Ok((mut c0, mut c1)) = c01.reborrow_mut().split_at_col_mut(1) else {
                    return false;
                };
                let (Some(s0), Some(s1), Some(s2)) = (
                    c0.col_slice_mut(row_start, 0, len),
                    c1.col_slice_mut(row_start, 0, len),
                    c2.col_slice_mut(row_start, 0, len),
                ) else {
                    return false;
                };
                solve_right_col_strip::<R, 3>(
                    prior_data,
                    prior_ld,
                    j0,
                    (row_start, row_end),
                    &neg_l,
                    &diag,
                    [s0, s1, s2],
                );
            }
            2 => {
                let Ok((mut c0, mut c1)) = cur.split_at_col_mut(1) else {
                    return false;
                };
                let (Some(s0), Some(s1)) = (
                    c0.col_slice_mut(row_start, 0, len),
                    c1.col_slice_mut(row_start, 0, len),
                ) else {
                    return false;
                };
                solve_right_col_strip::<R, 2>(
                    prior_data,
                    prior_ld,
                    j0,
                    (row_start, row_end),
                    &neg_l,
                    &diag,
                    [s0, s1],
                );
            }
            _ => {
                let Some(s0) = cur.col_slice_mut(row_start, 0, len) else {
                    return false;
                };
                solve_right_col_strip::<R, 1>(
                    prior_data,
                    prior_ld,
                    j0,
                    (row_start, row_end),
                    &neg_l,
                    &diag,
                    [s0],
                );
            }
        }
        j0 += w;
    }
    true
}

#[inline(always)]
fn solve_right_row_major_rows(
    b: &mut MatMut<'_, f64>,
    k: usize,
    neg_l: &[f64],
    ld: usize,
    diag: &[f64],
) -> usize {
    let m = b.nrows();
    let mut row_done = 0_usize;
    while row_done + 4 <= m {
        if let Some(r4) = b.row_slices_4_mut(row_done, 0, k) {
            for j in 0..k {
                let coeffs = &neg_l[j * ld..j * ld + j];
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
                let coeffs = &neg_l[j * ld..j * ld + j];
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
    row_done
}

#[inline(never)]
fn solve_right_row_major_packed<const CAP: usize>(
    l: MatRef<'_, f64>,
    b: &mut MatMut<'_, f64>,
) -> usize {
    let k = b.ncols();
    let mut neg_l = [[0.0_f64; CAP]; CAP];
    let mut diag = [1.0_f64; CAP];
    for j in 0..k {
        for (p, slot) in neg_l[j][..j].iter_mut().enumerate() {
            *slot = -l[(j, p)];
        }
        diag[j] = l[(j, j)];
    }
    let neg_l_flat = neg_l.as_flattened();
    with_fma(
        #[inline(always)]
        || solve_right_row_major_rows(b, k, neg_l_flat, CAP, &diag),
    )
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

    // Vectorize remaining column-major strips in a single `with_fma`: `8`-row strips across
    // `cols..k`, then `4`-row remainder strips (`m % 8 >= 4`, e.g., `m = 4..7`, rows `16..20` of
    // `m = 20`) across `0..k`, and any final `1..=3` rows directly in-place.
    if b.is_col_major() && (rows < m || cols < k) {
        let vec_rows = if cols > 0 { rows } else { (m / 8) * 8 };
        let r8_end = (vec_rows / 8) * 8;
        let r4_end = r8_end + ((vec_rows - r8_end) / 4) * 4;
        let mut ok = true;
        with_fma(
            #[inline(always)]
            || {
                if cols < k {
                    if r8_end > 0 && !sweep_right_col_strips::<8>(l, &mut b, 0, r8_end, cols) {
                        ok = false;
                        return;
                    }
                    if r4_end > r8_end
                        && !sweep_right_col_strips::<4>(l, &mut b, r8_end, r4_end, cols)
                    {
                        ok = false;
                        return;
                    }
                    if r4_end > 0 {
                        rows = r4_end;
                        cols = k;
                    }
                }
                if ok && cols == k && rows + 4 <= m {
                    let row_end4 = rows + ((m - rows) / 4) * 4;
                    if sweep_right_col_strips::<4>(l, &mut b, rows, row_end4, 0) {
                        rows = row_end4;
                    }
                } else if ok && cols == 0 && rows == 0 && m >= 4 {
                    let row_end4 = (m / 4) * 4;
                    if sweep_right_col_strips::<4>(l, &mut b, 0, row_end4, 0) {
                        rows = row_end4;
                        cols = k;
                    }
                }
                if rows < m || cols < k {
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
                    rows = m;
                    cols = k;
                }
            },
        );
    } else if rows == 0 && cols == 0 && b.is_row_major() {
        // Row-major `b` (`m × k`, `k <= 64`): when `l` is already strided row-major, read its
        // rows directly with ZERO `neg_l` stack buffer; otherwise use tiered `16 / 32 / 64` pack.
        if let Some((l_data, ldl)) = l.try_strided_row_major() {
            let mut row_done = 0_usize;
            with_fma(
                #[inline(always)]
                || {
                    while row_done + 4 <= m {
                        if let Some(r4) = b.row_slices_4_mut(row_done, 0, k) {
                            for j in 0..k {
                                let row = &l_data[j * ldl..j * ldl + j];
                                let mut x0 = r4[0][j];
                                let mut x1 = r4[1][j];
                                let mut x2 = r4[2][j];
                                let mut x3 = r4[3][j];
                                for (p, &lv) in row.iter().enumerate() {
                                    let c = -lv;
                                    x0 = c.mul_add(r4[0][p], x0);
                                    x1 = c.mul_add(r4[1][p], x1);
                                    x2 = c.mul_add(r4[2][p], x2);
                                    x3 = c.mul_add(r4[3][p], x3);
                                }
                                let d = l_data[j * ldl + j];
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
                                let row = &l_data[j * ldl..j * ldl + j];
                                let mut x0 = r1[j];
                                for (p, &lv) in row.iter().enumerate() {
                                    x0 = (-lv).mul_add(r1[p], x0);
                                }
                                r1[j] = x0 / l_data[j * ldl + j];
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
        } else {
            rows = if k <= 16 {
                solve_right_row_major_packed::<16>(l, &mut b)
            } else if k <= 32 {
                solve_right_row_major_packed::<32>(l, &mut b)
            } else {
                solve_right_row_major_packed::<TRSM_PANEL_MAX>(l, &mut b)
            };
            cols = k;
        }
    }

    if rows < m || cols < k {
        solve_right_panel_fringe(l, b, (rows, cols));
    }
    Ok(())
}
