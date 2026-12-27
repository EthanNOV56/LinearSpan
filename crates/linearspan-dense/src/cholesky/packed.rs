//! In-place Cholesky factorization and triangular solves for row-packed lower-triangular storage.
//!
//! An `n x n` lower-triangular matrix is stored row by row in a contiguous slice of length
//! `n * (n + 1) / 2`, where entry `(i, j)` for `0 <= j <= i < n` resides at linear index
//! `i * (i + 1) / 2 + j`. Every active row prefix `L[i, 0..=i]` is unit-stride contiguous,
//! allowing row-wise Cholesky–Banachiewicz factorization, forward substitution (`L x = b`), and
//! column-oriented backward substitution (`L^T x = b`) to stream contiguous slices with zero
//! heap allocations.

use linearspan_blas::blas1::with_fma;
use linearspan_core::{Error, Result, validate_finite_slice_named};

use super::cholesky_pivot;

/// Return the exact storage length `n * (n + 1) / 2` for a row-packed `n x n` lower triangle.
///
/// Entry `(i, j)` with `0 <= j <= i < n` resides at linear index `i * (i + 1) / 2 + j`.
/// Divides the even factor before multiplying so dimensions whose packed count fits in `usize`
/// never fail from premature `n * (n + 1)` overflow.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::packed_lower_len;
///
/// assert_eq!(packed_lower_len(0)?, 0);
/// assert_eq!(packed_lower_len(1)?, 1);
/// assert_eq!(packed_lower_len(4)?, 10);
/// assert!(packed_lower_len(usize::MAX).is_err());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`.
#[inline]
pub fn packed_lower_len(n: usize) -> Result<usize> {
    let len = if n & 1 == 0 {
        (n >> 1).checked_mul(n + 1)
    } else {
        n.checked_mul((n >> 1) + 1)
    };
    len.ok_or_else(|| Error::InvalidInput {
        detail: "packed lower-triangular matrix length overflows usize".to_owned(),
    })
}

/// Super-panel height pinned in L1d during row-packed Cholesky factorization.
const PACKED_SUPER_NB: usize = 16;

#[inline(always)]
const fn row_off(i: usize) -> usize {
    if i & 1 == 0 {
        (i >> 1) * (i + 1)
    } else {
        i * ((i >> 1) + 1)
    }
}

#[inline]
fn all_finite_fast(xs: &[f64]) -> bool {
    const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
    with_fma(
        #[inline(always)]
        || {
            let (chunks, rem) = xs.as_chunks::<8>();
            let mut bad = false;
            for c in chunks {
                let b0 = (c[0].to_bits() & EXP_MASK) == EXP_MASK;
                let b1 = (c[1].to_bits() & EXP_MASK) == EXP_MASK;
                let b2 = (c[2].to_bits() & EXP_MASK) == EXP_MASK;
                let b3 = (c[3].to_bits() & EXP_MASK) == EXP_MASK;
                let b4 = (c[4].to_bits() & EXP_MASK) == EXP_MASK;
                let b5 = (c[5].to_bits() & EXP_MASK) == EXP_MASK;
                let b6 = (c[6].to_bits() & EXP_MASK) == EXP_MASK;
                let b7 = (c[7].to_bits() & EXP_MASK) == EXP_MASK;
                bad |= b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7;
            }
            for &v in rem {
                bad |= (v.to_bits() & EXP_MASK) == EXP_MASK;
            }
            !bad
        },
    )
}

#[inline(always)]
fn reduce4(v: [f64; 4]) -> f64 {
    (v[0] + v[1]) + (v[2] + v[3])
}

#[inline(always)]
fn subtract_dot_4way(init: f64, a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = init;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb) {
        s0 = (-xa[0]).mul_add(xb[0], s0);
        s1 = (-xa[1]).mul_add(xb[1], s1);
        s2 = (-xa[2]).mul_add(xb[2], s2);
        s3 = (-xa[3]).mul_add(xb[3], s3);
    }
    for (&x, &y) in ra.iter().zip(rb) {
        s0 = (-x).mul_add(y, s0);
    }
    (s0 + s1) + (s2 + s3)
}

/// 4x2 register-blocked dot accumulation (`8` `[f64; 4]` accumulators + `6` loads = `14 <= 16` YMMs)
/// computing `init[a][b] - dot(r[a][..len], p[b][..len])` for `a in 0..4, b in 0..2`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "4x2 register-blocked microkernel operates directly on disjoint row slices inside with_fma."
)]
fn subtract_dots_4x2(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    p0: &[f64],
    p1: &[f64],
    init0: [f64; 2],
    init1: [f64; 2],
    init2: [f64; 2],
    init3: [f64; 2],
) -> [[f64; 2]; 4] {
    let mut s00 = [init0[0], 0.0, 0.0, 0.0];
    let mut s01 = [init0[1], 0.0, 0.0, 0.0];
    let mut s10 = [init1[0], 0.0, 0.0, 0.0];
    let mut s11 = [init1[1], 0.0, 0.0, 0.0];
    let mut s20 = [init2[0], 0.0, 0.0, 0.0];
    let mut s21 = [init2[1], 0.0, 0.0, 0.0];
    let mut s30 = [init3[0], 0.0, 0.0, 0.0];
    let mut s31 = [init3[1], 0.0, 0.0, 0.0];

    let (cr0, rr0) = r0.as_chunks::<4>();
    let (cr1, rr1) = r1.as_chunks::<4>();
    let (cr2, rr2) = r2.as_chunks::<4>();
    let (cr3, rr3) = r3.as_chunks::<4>();
    let (cp0, rp0) = p0.as_chunks::<4>();
    let (cp1, rp1) = p1.as_chunks::<4>();

    for (((((v0, v1), v2), v3), u0), u1) in cr0.iter().zip(cr1).zip(cr2).zip(cr3).zip(cp0).zip(cp1)
    {
        for k in 0..4 {
            let a0 = -v0[k];
            let a1 = -v1[k];
            let a2 = -v2[k];
            let a3 = -v3[k];
            let b0 = u0[k];
            let b1 = u1[k];
            s00[k] = a0.mul_add(b0, s00[k]);
            s01[k] = a0.mul_add(b1, s01[k]);
            s10[k] = a1.mul_add(b0, s10[k]);
            s11[k] = a1.mul_add(b1, s11[k]);
            s20[k] = a2.mul_add(b0, s20[k]);
            s21[k] = a2.mul_add(b1, s21[k]);
            s30[k] = a3.mul_add(b0, s30[k]);
            s31[k] = a3.mul_add(b1, s31[k]);
        }
    }
    for (((((&a0, &a1), &a2), &a3), &b0), &b1) in
        rr0.iter().zip(rr1).zip(rr2).zip(rr3).zip(rp0).zip(rp1)
    {
        s00[0] = (-a0).mul_add(b0, s00[0]);
        s01[0] = (-a0).mul_add(b1, s01[0]);
        s10[0] = (-a1).mul_add(b0, s10[0]);
        s11[0] = (-a1).mul_add(b1, s11[0]);
        s20[0] = (-a2).mul_add(b0, s20[0]);
        s21[0] = (-a2).mul_add(b1, s21[0]);
        s30[0] = (-a3).mul_add(b0, s30[0]);
        s31[0] = (-a3).mul_add(b1, s31[0]);
    }
    [
        [reduce4(s00), reduce4(s01)],
        [reduce4(s10), reduce4(s11)],
        [reduce4(s20), reduce4(s21)],
        [reduce4(s30), reduce4(s31)],
    ]
}

/// Solve 4 columns `j0..j0+4` of a 4-row micro-panel `(r0..r3)` against `prev_rows[j0..j0+4]`
/// using two `4x2` dot passes followed by an unrolled `4x4` lower-triangular TRSM.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "4-row packed Cholesky block solve operates on four disjoint mutable row slices."
)]
fn solve_4x4_cols_against_prev(
    prev_rows: &[f64],
    j0: usize,
    r0: &mut [f64],
    r1: &mut [f64],
    r2: &mut [f64],
    r3: &mut [f64],
    overflowed: &mut [bool; 4],
) {
    let off0 = row_off(j0);
    let pj0 = &prev_rows[off0..off0 + j0 + 1];
    let pj1 = &prev_rows[off0 + j0 + 1..off0 + 2 * j0 + 3];
    let pj2 = &prev_rows[off0 + 2 * j0 + 3..off0 + 3 * j0 + 6];
    let pj3 = &prev_rows[off0 + 3 * j0 + 6..off0 + 4 * j0 + 10];

    let t01 = subtract_dots_4x2(
        &r0[..j0],
        &r1[..j0],
        &r2[..j0],
        &r3[..j0],
        &pj0[..j0],
        &pj1[..j0],
        [r0[j0], r0[j0 + 1]],
        [r1[j0], r1[j0 + 1]],
        [r2[j0], r2[j0 + 1]],
        [r3[j0], r3[j0 + 1]],
    );
    let t23 = subtract_dots_4x2(
        &r0[..j0],
        &r1[..j0],
        &r2[..j0],
        &r3[..j0],
        &pj2[..j0],
        &pj3[..j0],
        [r0[j0 + 2], r0[j0 + 3]],
        [r1[j0 + 2], r1[j0 + 3]],
        [r2[j0 + 2], r2[j0 + 3]],
        [r3[j0 + 2], r3[j0 + 3]],
    );

    let d00 = pj0[j0];
    let l10 = pj1[j0];
    let d11 = pj1[j0 + 1];
    let l20 = pj2[j0];
    let l21 = pj2[j0 + 1];
    let d22 = pj2[j0 + 2];
    let l30 = pj3[j0];
    let l31 = pj3[j0 + 1];
    let l32 = pj3[j0 + 2];
    let d33 = pj3[j0 + 3];

    let rows: [&mut [f64]; 4] = [r0, r1, r2, r3];
    for (a, row) in rows.into_iter().enumerate() {
        let x0 = t01[a][0] / d00;
        let x1 = (-l10).mul_add(x0, t01[a][1]) / d11;
        let x2 = (-l21).mul_add(x1, (-l20).mul_add(x0, t23[a][0])) / d22;
        let x3 = (-l32).mul_add(x2, (-l31).mul_add(x1, (-l30).mul_add(x0, t23[a][1]))) / d33;
        overflowed[a] |= !(x0.is_finite() & x1.is_finite() & x2.is_finite() & x3.is_finite());
        row[j0] = x0;
        row[j0 + 1] = x1;
        row[j0 + 2] = x2;
        row[j0 + 3] = x3;
    }
}

/// Split four consecutive rows `i0..i0+4` out of a slice starting at `row_off(i0)`.
#[inline(always)]
fn split_4_rows_mut(
    slice: &mut [f64],
    i0: usize,
) -> (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) {
    let (r0, rest) = slice.split_at_mut(i0 + 1);
    let (r1, rest) = rest.split_at_mut(i0 + 2);
    let (r2, rest) = rest.split_at_mut(i0 + 3);
    let r3 = &mut rest[..i0 + 4];
    (r0, r1, r2, r3)
}

/// Accumulate all 10 lower-triangle symmetric dots of `L[i0..i0+4, i0..i0+4]` in a single pass
/// over `0..i0` (`10` `[f64; 4]` accumulators + `4` loads = `14 <= 16` YMMs) and factor the 4x4
/// diagonal block in exact ascending row order `a = 0..4`.
#[inline(always)]
fn factor_4x4_diag_block(
    i0: usize,
    r0: &mut [f64],
    r1: &mut [f64],
    r2: &mut [f64],
    r3: &mut [f64],
    overflowed: [bool; 4],
) -> Result<()> {
    let mut d00 = [r0[i0], 0.0, 0.0, 0.0];
    let mut d10 = [r1[i0], 0.0, 0.0, 0.0];
    let mut d11 = [r1[i0 + 1], 0.0, 0.0, 0.0];
    let mut d20 = [r2[i0], 0.0, 0.0, 0.0];
    let mut d21 = [r2[i0 + 1], 0.0, 0.0, 0.0];
    let mut d22 = [r2[i0 + 2], 0.0, 0.0, 0.0];
    let mut d30 = [r3[i0], 0.0, 0.0, 0.0];
    let mut d31 = [r3[i0 + 1], 0.0, 0.0, 0.0];
    let mut d32 = [r3[i0 + 2], 0.0, 0.0, 0.0];
    let mut d33 = [r3[i0 + 3], 0.0, 0.0, 0.0];

    let (c0, rem0) = r0[..i0].as_chunks::<4>();
    let (c1, rem1) = r1[..i0].as_chunks::<4>();
    let (c2, rem2) = r2[..i0].as_chunks::<4>();
    let (c3, rem3) = r3[..i0].as_chunks::<4>();
    for (((v0, v1), v2), v3) in c0.iter().zip(c1).zip(c2).zip(c3) {
        for k in 0..4 {
            let x0 = v0[k];
            let x1 = v1[k];
            let x2 = v2[k];
            let x3 = v3[k];
            d00[k] = (-x0).mul_add(x0, d00[k]);
            d10[k] = (-x1).mul_add(x0, d10[k]);
            d11[k] = (-x1).mul_add(x1, d11[k]);
            d20[k] = (-x2).mul_add(x0, d20[k]);
            d21[k] = (-x2).mul_add(x1, d21[k]);
            d22[k] = (-x2).mul_add(x2, d22[k]);
            d30[k] = (-x3).mul_add(x0, d30[k]);
            d31[k] = (-x3).mul_add(x1, d31[k]);
            d32[k] = (-x3).mul_add(x2, d32[k]);
            d33[k] = (-x3).mul_add(x3, d33[k]);
        }
    }
    for (((&x0, &x1), &x2), &x3) in rem0.iter().zip(rem1).zip(rem2).zip(rem3) {
        d00[0] = (-x0).mul_add(x0, d00[0]);
        d10[0] = (-x1).mul_add(x0, d10[0]);
        d11[0] = (-x1).mul_add(x1, d11[0]);
        d20[0] = (-x2).mul_add(x0, d20[0]);
        d21[0] = (-x2).mul_add(x1, d21[0]);
        d22[0] = (-x2).mul_add(x2, d22[0]);
        d30[0] = (-x3).mul_add(x0, d30[0]);
        d31[0] = (-x3).mul_add(x1, d31[0]);
        d32[0] = (-x3).mul_add(x2, d32[0]);
        d33[0] = (-x3).mul_add(x3, d33[0]);
    }

    let overflow_err = || Error::NumericalInstability {
        detail: "packed Cholesky entry overflowed during pivot division".to_owned(),
    };

    // Row a = 0
    if overflowed[0] {
        return Err(overflow_err());
    }
    let l00 = cholesky_pivot(reduce4(d00), i0)?;
    r0[i0] = l00;

    // Row a = 1
    if overflowed[1] {
        return Err(overflow_err());
    }
    let l10 = reduce4(d10) / l00;
    if !l10.is_finite() {
        return Err(overflow_err());
    }
    r1[i0] = l10;
    let l11 = cholesky_pivot((-l10).mul_add(l10, reduce4(d11)), i0 + 1)?;
    r1[i0 + 1] = l11;

    // Row a = 2
    if overflowed[2] {
        return Err(overflow_err());
    }
    let l20 = reduce4(d20) / l00;
    if !l20.is_finite() {
        return Err(overflow_err());
    }
    let l21 = (-l20).mul_add(l10, reduce4(d21)) / l11;
    if !l21.is_finite() {
        return Err(overflow_err());
    }
    r2[i0] = l20;
    r2[i0 + 1] = l21;
    let l22 = cholesky_pivot(
        (-l21).mul_add(l21, (-l20).mul_add(l20, reduce4(d22))),
        i0 + 2,
    )?;
    r2[i0 + 2] = l22;

    // Row a = 3
    if overflowed[3] {
        return Err(overflow_err());
    }
    let l30 = reduce4(d30) / l00;
    if !l30.is_finite() {
        return Err(overflow_err());
    }
    let l31 = (-l30).mul_add(l10, reduce4(d31)) / l11;
    if !l31.is_finite() {
        return Err(overflow_err());
    }
    let l32 = (-l31).mul_add(l21, (-l30).mul_add(l20, reduce4(d32))) / l22;
    if !l32.is_finite() {
        return Err(overflow_err());
    }
    r3[i0] = l30;
    r3[i0 + 1] = l31;
    r3[i0 + 2] = l32;
    let l33 = cholesky_pivot(
        (-l32).mul_add(l32, (-l31).mul_add(l31, (-l30).mul_add(l30, reduce4(d33)))),
        i0 + 3,
    )?;
    r3[i0 + 3] = l33;
    Ok(())
}

#[inline(always)]
fn factor_packed_inner(n: usize, packed_lower: &mut [f64]) -> Result<()> {
    let n_blk4 = n & !3;
    let mut b0 = 0_usize;
    while b0 < n_blk4 {
        let b_end = (b0 + PACKED_SUPER_NB).min(n_blk4);
        let mut panel_overflow = [false; PACKED_SUPER_NB];

        // Phase 1: stream `prev_rows[0..b0]` once from L2 across all 4-row micro-panels in `b0..b_end`.
        if b0 > 0 {
            let b0_off = row_off(b0);
            let (prev_rows, panel_rest) = packed_lower.split_at_mut(b0_off);
            let mut j0 = 0_usize;
            while j0 < b0 {
                let mut i0 = b0;
                while i0 < b_end {
                    let local_off = row_off(i0) - b0_off;
                    let (r0, r1, r2, r3) = split_4_rows_mut(&mut panel_rest[local_off..], i0);
                    let mut ov = [false; 4];
                    solve_4x4_cols_against_prev(prev_rows, j0, r0, r1, r2, r3, &mut ov);
                    let base = i0 - b0;
                    for a in 0..4 {
                        panel_overflow[base + a] |= ov[a];
                    }
                    i0 += 4;
                }
                j0 += 4;
            }
        }

        // Phase 2: factor each 4-row micro-panel in `b0..b_end` in ascending row order.
        let mut i0 = b0;
        while i0 < b_end {
            let i0_off = row_off(i0);
            let (prev_rows, rest) = packed_lower.split_at_mut(i0_off);
            let (r0, r1, r2, r3) = split_4_rows_mut(rest, i0);
            let base = i0 - b0;
            let mut ov = [
                panel_overflow[base],
                panel_overflow[base + 1],
                panel_overflow[base + 2],
                panel_overflow[base + 3],
            ];
            let mut j0 = b0;
            while j0 < i0 {
                solve_4x4_cols_against_prev(prev_rows, j0, r0, r1, r2, r3, &mut ov);
                j0 += 4;
            }
            factor_4x4_diag_block(i0, r0, r1, r2, r3, ov)?;
            i0 += 4;
        }
        b0 = b_end;
    }

    // Scalar tail for the final `n % 4` rows (`<= 3` rows).
    let mut row_offset = row_off(n_blk4);
    for i in n_blk4..n {
        let (prev_rows, rest) = packed_lower.split_at_mut(row_offset);
        let row_i = &mut rest[..=i];
        let mut prev_offset = 0_usize;
        for j in 0..i {
            let row_j = &prev_rows[prev_offset..prev_offset + j + 1];
            let acc = subtract_dot_4way(row_i[j], &row_i[..j], &row_j[..j]);
            let l_ij = acc / row_j[j];
            if !l_ij.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "packed Cholesky entry overflowed during pivot division".to_owned(),
                });
            }
            row_i[j] = l_ij;
            prev_offset += j + 1;
        }
        let diag = subtract_dot_4way(row_i[i], &row_i[..i], &row_i[..i]);
        row_i[i] = cholesky_pivot(diag, i)?;
        row_offset += i + 1;
    }
    Ok(())
}

#[inline(always)]
fn axpy_4way(alpha: f64, x: &[f64], y: &mut [f64]) {
    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks_mut::<4>();
    for (xa, ya) in cx.iter().zip(cy) {
        ya[0] = alpha.mul_add(xa[0], ya[0]);
        ya[1] = alpha.mul_add(xa[1], ya[1]);
        ya[2] = alpha.mul_add(xa[2], ya[2]);
        ya[3] = alpha.mul_add(xa[3], ya[3]);
    }
    for (&xv, yv) in rx.iter().zip(ry) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

#[inline(always)]
fn trsv_packed_lower_inner(n: usize, packed_lower: &[f64], rhs: &mut [f64]) -> bool {
    let mut i0 = 0_usize;
    let mut offset = 0_usize;
    while i0 + 4 <= n {
        let r0 = &packed_lower[offset..offset + i0 + 1];
        let off1 = offset + i0 + 1;
        let r1 = &packed_lower[off1..off1 + i0 + 2];
        let off2 = off1 + i0 + 2;
        let r2 = &packed_lower[off2..off2 + i0 + 3];
        let off3 = off2 + i0 + 3;
        let r3 = &packed_lower[off3..off3 + i0 + 4];
        offset = off3 + i0 + 4;

        let mut acc0 = rhs[i0];
        let mut acc1 = rhs[i0 + 1];
        let mut acc2 = rhs[i0 + 2];
        let mut acc3 = rhs[i0 + 3];
        if i0 > 0 {
            let mut s0 = [0.0_f64; 4];
            let mut s1 = [0.0_f64; 4];
            let mut s2 = [0.0_f64; 4];
            let mut s3 = [0.0_f64; 4];
            let (cx, rx) = rhs[..i0].as_chunks::<4>();
            let (c0, rem0) = r0[..i0].as_chunks::<4>();
            let (c1, rem1) = r1[..i0].as_chunks::<4>();
            let (c2, rem2) = r2[..i0].as_chunks::<4>();
            let (c3, rem3) = r3[..i0].as_chunks::<4>();
            for ((((vx, v0), v1), v2), v3) in cx.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
                for k in 0..4 {
                    let xk = vx[k];
                    s0[k] = (-v0[k]).mul_add(xk, s0[k]);
                    s1[k] = (-v1[k]).mul_add(xk, s1[k]);
                    s2[k] = (-v2[k]).mul_add(xk, s2[k]);
                    s3[k] = (-v3[k]).mul_add(xk, s3[k]);
                }
            }
            for ((((&xk, &v0), &v1), &v2), &v3) in rx.iter().zip(rem0).zip(rem1).zip(rem2).zip(rem3)
            {
                s0[0] = (-v0).mul_add(xk, s0[0]);
                s1[0] = (-v1).mul_add(xk, s1[0]);
                s2[0] = (-v2).mul_add(xk, s2[0]);
                s3[0] = (-v3).mul_add(xk, s3[0]);
            }
            acc0 += reduce4(s0);
            acc1 += reduce4(s1);
            acc2 += reduce4(s2);
            acc3 += reduce4(s3);
        }

        let x0 = acc0 / r0[i0];
        let x1 = (-r1[i0]).mul_add(x0, acc1) / r1[i0 + 1];
        let x2 = (-r2[i0 + 1]).mul_add(x1, (-r2[i0]).mul_add(x0, acc2)) / r2[i0 + 2];
        let x3 = (-r3[i0 + 2]).mul_add(x2, (-r3[i0 + 1]).mul_add(x1, (-r3[i0]).mul_add(x0, acc3)))
            / r3[i0 + 3];
        if !(x0.is_finite() & x1.is_finite() & x2.is_finite() & x3.is_finite()) {
            return false;
        }
        rhs[i0] = x0;
        rhs[i0 + 1] = x1;
        rhs[i0 + 2] = x2;
        rhs[i0 + 3] = x3;
        i0 += 4;
    }

    for i in i0..n {
        let row = &packed_lower[offset..offset + i + 1];
        let acc = subtract_dot_4way(rhs[i], &row[..i], &rhs[..i]);
        let xi = acc / row[i];
        if !xi.is_finite() {
            return false;
        }
        rhs[i] = xi;
        offset += i + 1;
    }
    true
}

#[inline(always)]
fn trsv_packed_lower_t_inner(
    n: usize,
    packed_lower: &[f64],
    mut offset: usize,
    rhs: &mut [f64],
) -> bool {
    let mut i_end = n;
    while i_end >= 4 {
        let i0 = i_end - 4;
        let off3 = offset - (i0 + 4);
        let r3 = &packed_lower[off3..offset];
        let off2 = off3 - (i0 + 3);
        let r2 = &packed_lower[off2..off3];
        let off1 = off2 - (i0 + 2);
        let r1 = &packed_lower[off1..off2];
        let off0 = off1 - (i0 + 1);
        let r0 = &packed_lower[off0..off1];
        offset = off0;

        let x3 = rhs[i0 + 3] / r3[i0 + 3];
        let x2 = (-r3[i0 + 2]).mul_add(x3, rhs[i0 + 2]) / r2[i0 + 2];
        let x1 = (-r2[i0 + 1]).mul_add(x2, (-r3[i0 + 1]).mul_add(x3, rhs[i0 + 1])) / r1[i0 + 1];
        let x0 =
            (-r1[i0]).mul_add(x1, (-r2[i0]).mul_add(x2, (-r3[i0]).mul_add(x3, rhs[i0]))) / r0[i0];
        if !(x0.is_finite() & x1.is_finite() & x2.is_finite() & x3.is_finite()) {
            return false;
        }
        rhs[i0] = x0;
        rhs[i0 + 1] = x1;
        rhs[i0 + 2] = x2;
        rhs[i0 + 3] = x3;

        if i0 > 0 {
            let s0 = -x0;
            let s1 = -x1;
            let s2 = -x2;
            let s3 = -x3;
            if s0 != 0.0 || s1 != 0.0 || s2 != 0.0 || s3 != 0.0 {
                let (cy, ry) = rhs[..i0].as_chunks_mut::<4>();
                let (c0, rem0) = r0[..i0].as_chunks::<4>();
                let (c1, rem1) = r1[..i0].as_chunks::<4>();
                let (c2, rem2) = r2[..i0].as_chunks::<4>();
                let (c3, rem3) = r3[..i0].as_chunks::<4>();
                for ((((yv, v0), v1), v2), v3) in cy.iter_mut().zip(c0).zip(c1).zip(c2).zip(c3) {
                    for k in 0..4 {
                        let t0 = s0.mul_add(v0[k], yv[k]);
                        let t1 = s1.mul_add(v1[k], t0);
                        let t2 = s2.mul_add(v2[k], t1);
                        yv[k] = s3.mul_add(v3[k], t2);
                    }
                }
                for ((((yv, &v0), &v1), &v2), &v3) in
                    ry.iter_mut().zip(rem0).zip(rem1).zip(rem2).zip(rem3)
                {
                    let t0 = s0.mul_add(v0, *yv);
                    let t1 = s1.mul_add(v1, t0);
                    let t2 = s2.mul_add(v2, t1);
                    *yv = s3.mul_add(v3, t2);
                }
            }
        }
        i_end = i0;
    }

    for i in (0..i_end).rev() {
        offset -= i + 1;
        let row = &packed_lower[offset..offset + i + 1];
        let xi = rhs[i] / row[i];
        if !xi.is_finite() {
            return false;
        }
        rhs[i] = xi;
        if xi != 0.0 && i > 0 {
            axpy_4way(-xi, &row[..i], &mut rhs[..i]);
        }
    }
    true
}

fn validate_packed_trsv(
    context: &str,
    n: usize,
    packed_lower: &[f64],
    rhs: &[f64],
) -> Result<usize> {
    let expected = packed_lower_len(n)?;
    if packed_lower.len() != expected {
        return Err(Error::DimensionMismatch {
            context: format!("{context} packed_lower length"),
            expected,
            actual: packed_lower.len(),
        });
    }
    if rhs.len() != n {
        return Err(Error::DimensionMismatch {
            context: format!("{context} rhs length"),
            expected: n,
            actual: rhs.len(),
        });
    }
    if !all_finite_fast(packed_lower) {
        validate_finite_slice_named("packed_lower", packed_lower)?;
    }
    if !all_finite_fast(rhs) {
        validate_finite_slice_named("rhs", rhs)?;
    }

    let mut row_offset = 0_usize;
    for i in 0..n {
        if packed_lower[row_offset + i] == 0.0 {
            return Err(Error::SingularMatrix {
                detail: format!("zero diagonal pivot at index {i} in {context}"),
            });
        }
        row_offset += i + 1;
    }
    Ok(expected)
}

/// Factor a symmetric positive definite `n x n` matrix `A = L L^T` **in place** in row-packed
/// lower-triangular storage (`i * (i + 1) / 2 + j` for `0 <= j <= i < n`).
///
/// Validates dimensions and finiteness of all `n * (n + 1) / 2` entries before modifying
/// `packed_lower`. An empty dimension `n == 0` with an empty slice returns `Ok(())`. Performs
/// strictly zero heap allocations on success.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::cholesky_packed_lower_in_place;
///
/// let mut packed = [4.0, 2.0, 5.0];
/// cholesky_packed_lower_in_place(2, &mut packed)?;
/// assert_eq!(packed, [2.0, 1.0, 2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`,
/// [`Error::DimensionMismatch`] if `packed_lower.len() != n * (n + 1) / 2`,
/// [`Error::NonFiniteInput`] at the earliest `NaN` or infinite entry in `packed_lower` (leaving
/// `packed_lower` untouched), [`Error::NotPositiveDefinite`] if a zero or negative pivot is
/// encountered, or [`Error::NumericalInstability`] if an off-diagonal division overflows.
pub fn cholesky_packed_lower_in_place(n: usize, packed_lower: &mut [f64]) -> Result<()> {
    let expected = packed_lower_len(n)?;
    if packed_lower.len() != expected {
        return Err(Error::DimensionMismatch {
            context: "cholesky_packed_lower_in_place packed_lower length".to_owned(),
            expected,
            actual: packed_lower.len(),
        });
    }
    if !all_finite_fast(packed_lower) {
        validate_finite_slice_named("packed_lower", packed_lower)?;
    }
    if n == 0 {
        return Ok(());
    }

    with_fma(
        #[inline(always)]
        || factor_packed_inner(n, packed_lower),
    )
}

/// Solve the lower-triangular system `L x = b` **in place** using a row-packed lower factor
/// (`i * (i + 1) / 2 + j` for `0 <= j <= i < n`), overwriting `rhs` with `x`.
///
/// Validates slice lengths, finiteness of `packed_lower` and `rhs`, and non-singularity of all
/// `n` diagonal pivots before modifying `rhs`. When `n == 0` and both slices are empty, returns
/// `Ok(())`. Performs strictly zero heap allocations on success.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::trsv_packed_lower_in_place;
///
/// let factor = [2.0, 1.0, 2.0];
/// let mut rhs = [2.0, 5.0];
/// trsv_packed_lower_in_place(2, &factor, &mut rhs)?;
/// assert_eq!(rhs, [1.0, 2.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`,
/// [`Error::DimensionMismatch`] if `packed_lower.len() != n * (n + 1) / 2` or `rhs.len() != n`,
/// [`Error::NonFiniteInput`] if `packed_lower` or `rhs` contains a non-finite entry,
/// [`Error::SingularMatrix`] if any diagonal entry of `packed_lower` is zero (all leaving `rhs`
/// untouched), or [`Error::NumericalInstability`] if an intermediate or solved entry overflows.
pub fn trsv_packed_lower_in_place(n: usize, packed_lower: &[f64], rhs: &mut [f64]) -> Result<()> {
    validate_packed_trsv("trsv_packed_lower_in_place", n, packed_lower, rhs)?;
    if n == 0 {
        return Ok(());
    }

    let finite = with_fma(
        #[inline(always)]
        || trsv_packed_lower_inner(n, packed_lower, rhs),
    );
    if !finite {
        return Err(Error::NumericalInstability {
            detail: "trsv_packed_lower_in_place overflowed to a non-finite value".to_owned(),
        });
    }
    Ok(())
}

/// Solve the transposed lower-triangular system `L^T x = b` **in place** using a row-packed
/// lower factor (`i * (i + 1) / 2 + j` for `0 <= j <= i < n`), overwriting `rhs` with `x`.
///
/// Validates slice lengths, finiteness of `packed_lower` and `rhs`, and non-singularity of all
/// `n` diagonal pivots before modifying `rhs`. When `n == 0` and both slices are empty, returns
/// `Ok(())`. Performs strictly zero heap allocations on success.
///
/// # Examples
///
/// ```
/// use linearspan_dense::cholesky::{
///     cholesky_packed_lower_in_place, trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
/// };
///
/// let mut factor = [4.0, 2.0, 5.0];
/// cholesky_packed_lower_in_place(2, &mut factor)?;
/// let mut x = [2.0, 5.0];
/// trsv_packed_lower_in_place(2, &factor, &mut x)?;
/// trsv_packed_lower_t_in_place(2, &factor, &mut x)?;
/// assert_eq!(x, [0.0, 1.0]);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `n * (n + 1) / 2` overflows `usize`,
/// [`Error::DimensionMismatch`] if `packed_lower.len() != n * (n + 1) / 2` or `rhs.len() != n`,
/// [`Error::NonFiniteInput`] if `packed_lower` or `rhs` contains a non-finite entry,
/// [`Error::SingularMatrix`] if any diagonal entry of `packed_lower` is zero (all leaving `rhs`
/// untouched), or [`Error::NumericalInstability`] if an intermediate or solved entry overflows.
pub fn trsv_packed_lower_t_in_place(n: usize, packed_lower: &[f64], rhs: &mut [f64]) -> Result<()> {
    let offset = validate_packed_trsv("trsv_packed_lower_t_in_place", n, packed_lower, rhs)?;
    if n == 0 {
        return Ok(());
    }

    let finite = with_fma(
        #[inline(always)]
        || trsv_packed_lower_t_inner(n, packed_lower, offset, rhs),
    );
    if !finite {
        return Err(Error::NumericalInstability {
            detail: "trsv_packed_lower_t_in_place overflowed to a non-finite value".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_core::{ColRef, Error, Mat, frobenius_norm, l2_norm};

    use super::{
        cholesky_packed_lower_in_place, packed_lower_len, trsv_packed_lower_in_place,
        trsv_packed_lower_t_in_place,
    };
    use crate::Cholesky;

    #[test]
    fn worked_two_by_two_factor_and_triangular_solves_are_exact() {
        let mut factor = [4.0, 2.0, 5.0];
        cholesky_packed_lower_in_place(2, &mut factor).unwrap();
        assert_eq!(factor, [2.0, 1.0, 2.0]);

        let mut z = [2.0, 5.0];
        trsv_packed_lower_in_place(2, &factor, &mut z).unwrap();
        assert_eq!(z, [1.0, 2.0]);

        let mut x = z;
        trsv_packed_lower_t_in_place(2, &factor, &mut x).unwrap();
        assert_eq!(x, [0.0, 1.0]);
    }

    #[test]
    fn seeded_spd_systems_match_dense_cholesky_across_orders() {
        fn next_unit(state: &mut u64) -> f64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * 2.0_f64.powi(-52) - 1.0
        }

        let orders: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 4, 5, 7, 8, 9, 16, 32]
        } else {
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 45,
            ]
        };
        let mut seed = 0x5eed_cafe_1234_9876_u64;

        for &n in orders {
            for shift in [1.0, 1e-4] {
                let b_mat = Mat::from_fn(n, n, |_, _| next_unit(&mut seed));
                let a = Mat::from_fn(n, n, |i, j| {
                    let mut sum = if i == j { shift * (n as f64) } else { 0.0 };
                    for k in 0..n {
                        sum += b_mat[(i, k)] * b_mat[(j, k)];
                    }
                    sum
                });
                let rhs: Vec<f64> = (0..n).map(|_| next_unit(&mut seed)).collect();

                let mut packed = Vec::with_capacity(packed_lower_len(n).unwrap());
                for i in 0..n {
                    for j in 0..=i {
                        packed.push(a[(i, j)]);
                    }
                }

                cholesky_packed_lower_in_place(n, &mut packed).unwrap();
                let dense = Cholesky::factor(a.as_ref()).unwrap();
                let dense_l = dense.lower_factor();

                let mut packed_l_mat = Mat::<f64>::zeros(n, n);
                let mut offset = 0_usize;
                for i in 0..n {
                    for j in 0..=i {
                        packed_l_mat[(i, j)] = packed[offset + j];
                    }
                    offset += i + 1;
                }
                let kappa_l = if shift >= 1.0 { 10.0 } else { 1e3 };
                let kappa_a = kappa_l * kappa_l;

                // Reconstruction residual ||L L^T - A||_F / ||A||_F at machine precision,
                // plus condition-scaled forward parity against dense Cholesky.
                let a_norm = frobenius_norm(a.as_ref()).unwrap();
                let recon_diff = Mat::from_fn(n, n, |i, j| {
                    let mut s = 0.0;
                    for k in 0..=i.min(j) {
                        s += packed_l_mat[(i, k)] * packed_l_mat[(j, k)];
                    }
                    s - a[(i, j)]
                });
                let recon_err = frobenius_norm(recon_diff.as_ref()).unwrap() / a_norm;
                assert!(
                    recon_err <= 1e-14,
                    "n={n} shift={shift} recon_err={recon_err:e}"
                );

                let l_norm = frobenius_norm(dense_l).unwrap();
                let diff_l = Mat::from_fn(n, n, |i, j| packed_l_mat[(i, j)] - dense_l[(i, j)]);
                let rel_l = frobenius_norm(diff_l.as_ref()).unwrap() / l_norm;
                assert!(
                    rel_l <= 1e-14 * kappa_l,
                    "n={n} shift={shift} rel_l={rel_l:e}"
                );

                let want_z = dense.solve_lower(ColRef::from_slice(&rhs)).unwrap();
                let mut got_z = rhs.clone();
                trsv_packed_lower_in_place(n, &packed, &mut got_z).unwrap();
                let diff_z: Vec<f64> = got_z
                    .iter()
                    .zip(want_z.as_slice())
                    .map(|(g, w)| g - w)
                    .collect();
                assert!(
                    l2_norm(&diff_z) <= 1e-14 * kappa_l * l2_norm(want_z.as_slice()).max(1.0),
                    "n={n} shift={shift}"
                );
                let res_z: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut lz_i = 0.0;
                        for j in 0..=i {
                            lz_i += packed_l_mat[(i, j)] * got_z[j];
                        }
                        lz_i - rhs[i]
                    })
                    .collect();
                assert!(
                    l2_norm(&res_z) <= 1e-14 * (l_norm * l2_norm(&got_z) + l2_norm(&rhs)),
                    "n={n} shift={shift}"
                );

                let want_u = dense.solve_upper_t(ColRef::from_slice(&rhs)).unwrap();
                let mut got_u = rhs.clone();
                trsv_packed_lower_t_in_place(n, &packed, &mut got_u).unwrap();
                let diff_u: Vec<f64> = got_u
                    .iter()
                    .zip(want_u.as_slice())
                    .map(|(g, w)| g - w)
                    .collect();
                assert!(
                    l2_norm(&diff_u) <= 1e-14 * kappa_l * l2_norm(want_u.as_slice()).max(1.0),
                    "n={n} shift={shift}"
                );
                let res_u: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut ltu_i = 0.0;
                        for j in i..n {
                            ltu_i += packed_l_mat[(j, i)] * got_u[j];
                        }
                        ltu_i - rhs[i]
                    })
                    .collect();
                assert!(
                    l2_norm(&res_u) <= 1e-14 * (l_norm * l2_norm(&got_u) + l2_norm(&rhs)),
                    "n={n} shift={shift}"
                );

                // Full SPD solve L L^T x = rhs and backward residual ||A x - rhs||_2.
                let mut x = got_z;
                trsv_packed_lower_t_in_place(n, &packed, &mut x).unwrap();
                let want_x = dense.solve(ColRef::from_slice(&rhs)).unwrap();
                let diff_x: Vec<f64> = x
                    .iter()
                    .zip(want_x.as_slice())
                    .map(|(g, w)| g - w)
                    .collect();
                let x_norm = l2_norm(&x);
                assert!(
                    l2_norm(&diff_x) <= 1e-13 * kappa_a * x_norm.max(1.0),
                    "n={n} shift={shift}"
                );

                let residual: Vec<f64> = (0..n)
                    .map(|i| {
                        let mut ax_i = 0.0;
                        for j in 0..n {
                            ax_i += a[(i, j)] * x[j];
                        }
                        ax_i - rhs[i]
                    })
                    .collect();
                let bwd_err = l2_norm(&residual) / (a_norm * x_norm + l2_norm(&rhs));
                assert!(bwd_err <= 1e-14, "n={n} shift={shift} bwd_err={bwd_err:e}");
            }
        }
    }

    #[test]
    fn empty_dimensions_length_overflow_and_mismatched_slices_fail_closed() {
        assert_eq!(packed_lower_len(0).unwrap(), 0);
        assert_eq!(packed_lower_len(1).unwrap(), 1);
        assert_eq!(packed_lower_len(2).unwrap(), 3);
        assert_eq!(packed_lower_len(32).unwrap(), 528);

        // Empty n = 0 succeeds only when slices are also empty.
        cholesky_packed_lower_in_place(0, &mut []).unwrap();
        trsv_packed_lower_in_place(0, &[], &mut []).unwrap();
        trsv_packed_lower_t_in_place(0, &[], &mut []).unwrap();

        let mut extra = [1.0];
        assert!(matches!(
            cholesky_packed_lower_in_place(0, &mut extra),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 1,
                ..
            })
        ));
        assert_eq!(extra, [1.0]);
        assert!(matches!(
            trsv_packed_lower_in_place(0, &extra, &mut []),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            trsv_packed_lower_t_in_place(0, &[], &mut extra),
            Err(Error::DimensionMismatch {
                expected: 0,
                actual: 1,
                ..
            })
        ));
        assert_eq!(extra, [1.0]);

        // Overflow checks, including boundary where n * (n + 1) overflows usize on 64-bit
        // while n * (n + 1) / 2 fits.
        #[cfg(target_pointer_width = "64")]
        {
            let boundary = 1_usize << 32;
            assert_eq!(
                packed_lower_len(boundary).unwrap(),
                (1_usize << 31) * (boundary + 1)
            );
            assert!(matches!(
                packed_lower_len(1_usize << 33),
                Err(Error::InvalidInput { .. })
            ));
        }
        for huge in [usize::MAX - 1, usize::MAX] {
            assert!(matches!(
                packed_lower_len(huge),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                cholesky_packed_lower_in_place(huge, &mut []),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                trsv_packed_lower_in_place(huge, &[], &mut []),
                Err(Error::InvalidInput { .. })
            ));
            assert!(matches!(
                trsv_packed_lower_t_in_place(huge, &[], &mut []),
                Err(Error::InvalidInput { .. })
            ));
        }

        // Wrong packed_lower and rhs lengths preserve caller buffers.
        let mut short = [4.0, 2.0];
        assert!(matches!(
            cholesky_packed_lower_in_place(2, &mut short),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert_eq!(short, [4.0, 2.0]);

        let factor = [2.0, 1.0, 2.0];
        let mut rhs3 = [1.0, 2.0, 3.0];
        assert!(matches!(
            trsv_packed_lower_in_place(2, &short, &mut [1.0, 2.0]),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            trsv_packed_lower_in_place(2, &factor, &mut rhs3),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            trsv_packed_lower_t_in_place(2, &factor, &mut rhs3),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert_eq!(rhs3, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn nonpositive_pivots_singular_diagonals_nonfinite_and_overflow_fail_closed() {
        // Subnormal positive 1x1 pivot succeeds.
        let mut tiny_spd = [f64::from_bits(1)];
        cholesky_packed_lower_in_place(1, &mut tiny_spd).unwrap();
        assert_eq!(tiny_spd, [2.0_f64.powi(-537)]);

        // Zero and negative pivots at leading and trailing positions report exact pivot_index.
        for (input, expected_idx, expected_val) in [
            ([0.0, 1.0, 2.0], 0, 0.0),
            ([-0.0, 1.0, 2.0], 0, 0.0),
            ([-4.0, 1.0, 2.0], 0, -4.0),
            ([4.0, 2.0, 1.0], 1, 0.0),
            ([4.0, 3.0, 2.0], 1, -0.25),
        ] {
            let mut buf = input;
            assert_eq!(
                cholesky_packed_lower_in_place(2, &mut buf),
                Err(Error::NotPositiveDefinite {
                    pivot_index: expected_idx,
                    pivot_value: expected_val,
                })
            );
        }

        // Zero diagonal pivots in trsv fail before modifying rhs; zero off-diagonals succeed.
        let mut diag_only = [2.0, 0.0, 4.0, 0.0, 0.0, 5.0];
        let mut rhs = [6.0, 8.0, 15.0];
        trsv_packed_lower_in_place(3, &diag_only, &mut rhs).unwrap();
        assert_eq!(rhs, [3.0, 2.0, 3.0]);
        trsv_packed_lower_t_in_place(3, &diag_only, &mut rhs).unwrap();
        assert_eq!(rhs, [1.5, 0.5, 0.6]);

        for (zero_diag_pos, diag_idx) in [(0, 0), (1, 2), (2, 5)] {
            for zero in [0.0, -0.0] {
                diag_only = [2.0, 1.0, 4.0, -1.0, 0.5, 5.0];
                diag_only[diag_idx] = zero;
                let orig_rhs = [3.0, -2.0, 7.0];
                let mut b1 = orig_rhs;
                let mut b2 = orig_rhs;
                assert!(
                    matches!(
                        trsv_packed_lower_in_place(3, &diag_only, &mut b1),
                        Err(Error::SingularMatrix { .. })
                    ),
                    "pos={zero_diag_pos}"
                );
                assert_eq!(b1, orig_rhs);
                assert!(
                    matches!(
                        trsv_packed_lower_t_in_place(3, &diag_only, &mut b2),
                        Err(Error::SingularMatrix { .. })
                    ),
                    "pos={zero_diag_pos}"
                );
                assert_eq!(b2, orig_rhs);
            }
        }

        // Non-finite inputs fail before any buffer mutation, reporting earliest index and
        // `packed_lower` before `rhs`.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for idx in 0..6 {
                let mut base = [4.0, 1.0, 4.0, 0.5, 0.5, 4.0];
                base[idx] = bad;
                let snapshot = base.map(f64::to_bits);
                assert_eq!(
                    cholesky_packed_lower_in_place(3, &mut base),
                    Err(Error::NonFiniteInput {
                        name: "packed_lower".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(base.map(f64::to_bits), snapshot);

                let mut zero_rhs = [0.0; 3];
                assert_eq!(
                    trsv_packed_lower_in_place(3, &base, &mut zero_rhs),
                    Err(Error::NonFiniteInput {
                        name: "packed_lower".to_owned(),
                        index: idx,
                    })
                );
                assert_eq!(zero_rhs, [0.0; 3]);
                assert_eq!(
                    trsv_packed_lower_t_in_place(3, &base, &mut [f64::NAN; 3]),
                    Err(Error::NonFiniteInput {
                        name: "packed_lower".to_owned(),
                        index: idx,
                    })
                );
            }
            for r_idx in 0..3 {
                let clean = [2.0, 1.0, 2.0, 0.5, 0.5, 2.0];
                let mut bad_rhs = [1.0; 3];
                bad_rhs[r_idx] = bad;
                let snap = bad_rhs.map(f64::to_bits);
                assert_eq!(
                    trsv_packed_lower_in_place(3, &clean, &mut bad_rhs),
                    Err(Error::NonFiniteInput {
                        name: "rhs".to_owned(),
                        index: r_idx,
                    })
                );
                assert_eq!(bad_rhs.map(f64::to_bits), snap);
                assert_eq!(
                    trsv_packed_lower_t_in_place(3, &clean, &mut bad_rhs),
                    Err(Error::NonFiniteInput {
                        name: "rhs".to_owned(),
                        index: r_idx,
                    })
                );
                assert_eq!(bad_rhs.map(f64::to_bits), snap);
            }
        }

        // Off-diagonal Cholesky division overflow and trsv forward/backward overflows fail closed.
        let mut chol_overflow = [f64::from_bits(1), 1e300, 1e308];
        assert!(matches!(
            cholesky_packed_lower_in_place(2, &mut chol_overflow),
            Err(Error::NumericalInstability { .. })
        ));

        let tiny_diag = [1e-20, 1.0, 1.0];
        assert!(matches!(
            trsv_packed_lower_in_place(2, &tiny_diag, &mut [1e300, 1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        let tiny_last = [1.0, 1.0, 1e-20];
        assert!(matches!(
            trsv_packed_lower_t_in_place(2, &tiny_last, &mut [1.0, 1e300]),
            Err(Error::NumericalInstability { .. })
        ));
        let huge_off = [1.0, 1e200, 1.0];
        assert!(matches!(
            trsv_packed_lower_in_place(2, &huge_off, &mut [1e200, -1e308]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            trsv_packed_lower_t_in_place(2, &huge_off, &mut [1.0, -1e200]),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
