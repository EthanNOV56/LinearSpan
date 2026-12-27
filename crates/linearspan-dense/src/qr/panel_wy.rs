//! L1-tiled zero-pack direct compact-WY application (`nrhs <= 16`) and hoisted-`with_fma`
//! sub-blocked Householder panel factorization (`NB_MICRO = 8`) with recursive compact-WY `T`
//! construction, shared by [`super::ColPivQr`], [`super::UnpivotedQr`], and TSQR leaves.

use linearspan_blas::{blas1::with_fma, householder_reflector};
use linearspan_core::{Error, MatMut, MatRef, Result};

use super::QR_NB;
use super::unpivoted::in_fast_apply_window;
use crate::pow2_f64;

/// Maximum RHS column count routed through the L1-blocked zero-pack direct compact-WY kernel.
/// Above this width (`n > 16`), `linearspan-blas`'s full BLIS `8x6` packed GEMM is active.
pub(super) const DIRECT_WY_MAX_NRHS: usize = 16;

/// Micro-panel width for hoisted-`with_fma` sub-blocked Householder panel factorization.
const NB_MICRO: usize = 8;

/// L1-resident row strip height for `V^T * src` accumulation (`128` rows × `8` `src` cols =
/// `8 KiB` + `2` `V` cols = `2 KiB` -> `10 KiB <= 32 KiB` L1d).
const DIRECT_WY_VT_ROW_BLK: usize = 128;

/// L1-resident row strip height for `dst = src - V * W` updates (`64 * 48 * 8 = 24 KiB` of `V`
/// stays 100% L1d-resident across all `n <= 16` RHS columns, with in-register `4`-row × `W`-col
/// accumulators eliminating both stack tiles and repeated RMW passes over `dst`).
const DIRECT_WY_UPDATE_ROW_BLK: usize = 64;

/// Safe ordinary exponent window `[2^-480, 2^480]` within which `sum x_i^2` never overflows
/// `f64::MAX` or underflows into subnormals.
const REFL_ORD_LO_BITS: u64 = pow2_f64(-480).to_bits();
const REFL_ORD_HI_BITS: u64 = pow2_f64(480).to_bits();

#[inline(always)]
fn fast_window_bits(flat: &[f64]) -> u64 {
    const LO_PLUS_1: u64 = pow2_f64(-900).to_bits() + 1;
    const HI_MINUS_1: u64 = pow2_f64(900).to_bits() - 1;
    let (chunks, rem) = flat.as_chunks::<8>();
    let mut acc0 = [0_u64; 4];
    let mut acc1 = [0_u64; 4];
    for ch in chunks {
        for lane in 0..4 {
            let v0 = ch[lane].to_bits() & 0x7fff_ffff_ffff_ffff;
            let b0 = v0.wrapping_sub(LO_PLUS_1) | HI_MINUS_1.wrapping_sub(v0);
            acc0[lane] |= b0 & v0.wrapping_neg();
            let v1 = ch[lane + 4].to_bits() & 0x7fff_ffff_ffff_ffff;
            let b1 = v1.wrapping_sub(LO_PLUS_1) | HI_MINUS_1.wrapping_sub(v1);
            acc1[lane] |= b1 & v1.wrapping_neg();
        }
    }
    let mut flags =
        ((acc0[0] | acc0[1]) | (acc0[2] | acc0[3])) | ((acc1[0] | acc1[1]) | (acc1[2] | acc1[3]));
    for &x in rem {
        let v = x.to_bits() & 0x7fff_ffff_ffff_ffff;
        let bad = v.wrapping_sub(LO_PLUS_1) | HI_MINUS_1.wrapping_sub(v);
        flags |= bad & v.wrapping_neg();
    }
    flags
}

/// Branchless vectorizable check equivalent to `in_fast_apply_window` over a contiguous slice:
/// returns `true` iff every element is either `±0.0` or strictly inside `(2^-900, 2^900)` in
/// magnitude (rejecting subnormals, extreme scales, `±Inf`, and `NaN`).
#[inline]
pub(super) fn fast_apply_window_slice(flat: &[f64]) -> bool {
    with_fma(
        #[inline(always)]
        || fast_window_bits(flat) >> 63 == 0,
    )
}

#[inline]
pub(super) fn within_fast_apply_window_fast(mat: MatRef<'_, f64>) -> bool {
    if let Some(flat) = mat
        .try_as_col_major_slice()
        .or_else(|| mat.try_as_row_major_slice())
    {
        return fast_apply_window_slice(flat);
    }
    if let Some((data, stride)) = mat.try_strided_col_major() {
        let m = mat.nrows();
        return (0..mat.ncols())
            .all(|j| fast_apply_window_slice(&data[j * stride..j * stride + m]));
    }
    if let Some((data, stride)) = mat.try_strided_row_major() {
        let n = mat.ncols();
        return (0..mat.nrows())
            .all(|i| fast_apply_window_slice(&data[i * stride..i * stride + n]));
    }
    for j in 0..mat.ncols() {
        for i in 0..mat.nrows() {
            if !in_fast_apply_window(&mat[(i, j)]) {
                return false;
            }
        }
    }
    true
}

/// Accumulate `dst[..n] += w0 * r0 + w1 * r1 + w2 * r2 + w3 * r3` (processing 4 source rows per
/// pass across `dst`, auto-vectorized to AVX2+FMA for `n >= 4`).
#[inline(always)]
fn wy_add_rows(dst: &mut [f64], src: &[f64], coeff: impl Fn(usize) -> f64) {
    let n = dst.len();
    let count = src.len() / n;
    let mut p = 0_usize;
    while p + 4 <= count {
        let rows = &src[p * n..(p + 4) * n];
        let (a, rows) = rows.split_at(n);
        let (b, rows) = rows.split_at(n);
        let (c, d) = rows.split_at(n);
        let (w0, w1, w2, w3) = (coeff(p), coeff(p + 1), coeff(p + 2), coeff(p + 3));
        for i in 0..n {
            let x = w0.mul_add(a[i], dst[i]);
            let y = w1.mul_add(b[i], x);
            let z = w2.mul_add(c[i], y);
            dst[i] = w3.mul_add(d[i], z);
        }
        p += 4;
    }
    for (idx, row) in src[p * n..].chunks_exact(n).enumerate() {
        let w = coeff(p + idx);
        for (d, &r) in dst.iter_mut().zip(row) {
            *d = w.mul_add(r, *d);
        }
    }
}

/// Accumulate `2 x 4` tile of `(v0, v1)^T * (s0..s3)` into `w[j..j+2, c0..c0+4]`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Inner 2x4 AVX2/FMA microkernel operates on register-resident slices inside with_fma."
)]
fn accum_vt_2x4(
    v0: &[f64],
    v1: &[f64],
    s0: &[f64],
    s1: &[f64],
    s2: &[f64],
    s3: &[f64],
    w: &mut [f64],
    j: usize,
    c0: usize,
    n: usize,
) {
    let (v0c, v0r) = v0.as_chunks::<4>();
    let (v1c, v1r) = v1.as_chunks::<4>();
    let (s0c, s0r) = s0.as_chunks::<4>();
    let (s1c, s1r) = s1.as_chunks::<4>();
    let (s2c, s2r) = s2.as_chunks::<4>();
    let (s3c, s3r) = s3.as_chunks::<4>();
    let nc = v0c
        .len()
        .min(v1c.len())
        .min(s0c.len())
        .min(s1c.len())
        .min(s2c.len())
        .min(s3c.len());
    let (v0c, v1c) = (&v0c[..nc], &v1c[..nc]);
    let (s0c, s1c, s2c, s3c) = (&s0c[..nc], &s1c[..nc], &s2c[..nc], &s3c[..nc]);

    let mut a00 = [0.0_f64; 4];
    let mut a01 = [0.0_f64; 4];
    let mut a02 = [0.0_f64; 4];
    let mut a03 = [0.0_f64; 4];
    let mut a10 = [0.0_f64; 4];
    let mut a11 = [0.0_f64; 4];
    let mut a12 = [0.0_f64; 4];
    let mut a13 = [0.0_f64; 4];

    for idx in 0..nc {
        let x0 = v0c[idx];
        let x1 = v1c[idx];
        let y0 = s0c[idx];
        for lane in 0..4 {
            a00[lane] = x0[lane].mul_add(y0[lane], a00[lane]);
            a10[lane] = x1[lane].mul_add(y0[lane], a10[lane]);
        }
        let y1 = s1c[idx];
        for lane in 0..4 {
            a01[lane] = x0[lane].mul_add(y1[lane], a01[lane]);
            a11[lane] = x1[lane].mul_add(y1[lane], a11[lane]);
        }
        let y2 = s2c[idx];
        for lane in 0..4 {
            a02[lane] = x0[lane].mul_add(y2[lane], a02[lane]);
            a12[lane] = x1[lane].mul_add(y2[lane], a12[lane]);
        }
        let y3 = s3c[idx];
        for lane in 0..4 {
            a03[lane] = x0[lane].mul_add(y3[lane], a03[lane]);
            a13[lane] = x1[lane].mul_add(y3[lane], a13[lane]);
        }
    }
    let mut t00 = (a00[0] + a00[1]) + (a00[2] + a00[3]);
    let mut t01 = (a01[0] + a01[1]) + (a01[2] + a01[3]);
    let mut t02 = (a02[0] + a02[1]) + (a02[2] + a02[3]);
    let mut t03 = (a03[0] + a03[1]) + (a03[2] + a03[3]);
    let mut t10 = (a10[0] + a10[1]) + (a10[2] + a10[3]);
    let mut t11 = (a11[0] + a11[1]) + (a11[2] + a11[3]);
    let mut t12 = (a12[0] + a12[1]) + (a12[2] + a12[3]);
    let mut t13 = (a13[0] + a13[1]) + (a13[2] + a13[3]);
    let nr = v0r
        .len()
        .min(v1r.len())
        .min(s0r.len())
        .min(s1r.len())
        .min(s2r.len())
        .min(s3r.len());
    let (v0r, v1r) = (&v0r[..nr], &v1r[..nr]);
    let (s0r, s1r, s2r, s3r) = (&s0r[..nr], &s1r[..nr], &s2r[..nr], &s3r[..nr]);
    for idx in 0..nr {
        let (x0, x1) = (v0r[idx], v1r[idx]);
        t00 = x0.mul_add(s0r[idx], t00);
        t01 = x0.mul_add(s1r[idx], t01);
        t02 = x0.mul_add(s2r[idx], t02);
        t03 = x0.mul_add(s3r[idx], t03);
        t10 = x1.mul_add(s0r[idx], t10);
        t11 = x1.mul_add(s1r[idx], t11);
        t12 = x1.mul_add(s2r[idx], t12);
        t13 = x1.mul_add(s3r[idx], t13);
    }
    w[j * n + c0] += t00;
    w[j * n + c0 + 1] += t01;
    w[j * n + c0 + 2] += t02;
    w[j * n + c0 + 3] += t03;
    w[(j + 1) * n + c0] += t10;
    w[(j + 1) * n + c0 + 1] += t11;
    w[(j + 1) * n + c0 + 2] += t12;
    w[(j + 1) * n + c0 + 3] += t13;
}

/// Accumulate `1 x 4` tile of `v0^T * (s0..s3)` into `w[j, c0..c0+4]`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Inner 1x4 AVX2/FMA microkernel operates on register-resident slices inside with_fma."
)]
fn accum_vt_1x4(
    v0: &[f64],
    s0: &[f64],
    s1: &[f64],
    s2: &[f64],
    s3: &[f64],
    w: &mut [f64],
    j: usize,
    c0: usize,
    n: usize,
) {
    let (v0c, v0r) = v0.as_chunks::<4>();
    let (s0c, s0r) = s0.as_chunks::<4>();
    let (s1c, s1r) = s1.as_chunks::<4>();
    let (s2c, s2r) = s2.as_chunks::<4>();
    let (s3c, s3r) = s3.as_chunks::<4>();
    let nc = v0c
        .len()
        .min(s0c.len())
        .min(s1c.len())
        .min(s2c.len())
        .min(s3c.len());
    let v0c = &v0c[..nc];
    let (s0c, s1c, s2c, s3c) = (&s0c[..nc], &s1c[..nc], &s2c[..nc], &s3c[..nc]);
    let mut a0 = [0.0_f64; 4];
    let mut a1 = [0.0_f64; 4];
    let mut a2 = [0.0_f64; 4];
    let mut a3 = [0.0_f64; 4];
    for idx in 0..nc {
        let x0 = v0c[idx];
        let (y0, y1, y2, y3) = (s0c[idx], s1c[idx], s2c[idx], s3c[idx]);
        for lane in 0..4 {
            a0[lane] = x0[lane].mul_add(y0[lane], a0[lane]);
            a1[lane] = x0[lane].mul_add(y1[lane], a1[lane]);
            a2[lane] = x0[lane].mul_add(y2[lane], a2[lane]);
            a3[lane] = x0[lane].mul_add(y3[lane], a3[lane]);
        }
    }
    let mut t0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut t1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let mut t2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
    let mut t3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
    let nr = v0r
        .len()
        .min(s0r.len())
        .min(s1r.len())
        .min(s2r.len())
        .min(s3r.len());
    let v0r = &v0r[..nr];
    let (s0r, s1r, s2r, s3r) = (&s0r[..nr], &s1r[..nr], &s2r[..nr], &s3r[..nr]);
    for idx in 0..nr {
        let x0 = v0r[idx];
        t0 = x0.mul_add(s0r[idx], t0);
        t1 = x0.mul_add(s1r[idx], t1);
        t2 = x0.mul_add(s2r[idx], t2);
        t3 = x0.mul_add(s3r[idx], t3);
    }
    w[j * n + c0] += t0;
    w[j * n + c0 + 1] += t1;
    w[j * n + c0 + 2] += t2;
    w[j * n + c0 + 3] += t3;
}

/// Accumulate `2 x 1` tile of `(v0, v1)^T * s` into `w[j..j+2, c]`.
#[inline(always)]
fn accum_vt_2x1(v0: &[f64], v1: &[f64], s: &[f64], w: &mut [f64], j: usize, c: usize, n: usize) {
    let (v0c, v0r) = v0.as_chunks::<4>();
    let (v1c, v1r) = v1.as_chunks::<4>();
    let (sc, sr) = s.as_chunks::<4>();
    let nc = v0c.len().min(v1c.len()).min(sc.len());
    let (v0c, v1c, sc) = (&v0c[..nc], &v1c[..nc], &sc[..nc]);
    let mut a0 = [0.0_f64; 4];
    let mut a1 = [0.0_f64; 4];
    for idx in 0..nc {
        let (x0, x1, y) = (v0c[idx], v1c[idx], sc[idx]);
        for lane in 0..4 {
            a0[lane] = x0[lane].mul_add(y[lane], a0[lane]);
            a1[lane] = x1[lane].mul_add(y[lane], a1[lane]);
        }
    }
    let mut t0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut t1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let nr = v0r.len().min(v1r.len()).min(sr.len());
    let (v0r, v1r, sr) = (&v0r[..nr], &v1r[..nr], &sr[..nr]);
    for idx in 0..nr {
        t0 = v0r[idx].mul_add(sr[idx], t0);
        t1 = v1r[idx].mul_add(sr[idx], t1);
    }
    w[j * n + c] += t0;
    w[(j + 1) * n + c] += t1;
}

/// Accumulate `1 x 1` tile of `v0^T * s` into `w[j, c]`.
#[inline(always)]
fn accum_vt_1x1(v0: &[f64], s: &[f64], w: &mut [f64], j: usize, c: usize, n: usize) {
    let (v0c, v0r) = v0.as_chunks::<4>();
    let (sc, sr) = s.as_chunks::<4>();
    let nc = v0c.len().min(sc.len());
    let (v0c, sc) = (&v0c[..nc], &sc[..nc]);
    let mut a0 = [0.0_f64; 4];
    for idx in 0..nc {
        let (x0, y) = (v0c[idx], sc[idx]);
        for lane in 0..4 {
            a0[lane] = x0[lane].mul_add(y[lane], a0[lane]);
        }
    }
    let mut t0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let nr = v0r.len().min(sr.len());
    let (v0r, sr) = (&v0r[..nr], &sr[..nr]);
    for idx in 0..nr {
        t0 = v0r[idx].mul_add(sr[idx], t0);
    }
    w[j * n + c] += t0;
}

/// Accumulate `w[j * n + c] += sum_i v[k + i, j] * src[k + i, c]` over `tail_rows` rows in
/// `128`-row × `8`-col L1d-resident slabs (`10 KiB <= 32 KiB` L1d), streaming each `(v_j0, v_j1)`
/// pair from L2 **once** across both 4-column RHS groups (`0..4` and `4..8`) with fused
/// fast-window verification.
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "Dedicated out-of-line AVX2/FMA kernel guarantees vectorization inside with_fma."
)]
fn accum_vt_tail_col_major(
    v_data: &[f64],
    v_cs: usize,
    v_row_off: usize,
    k: usize,
    src_data: &[f64],
    src_cs: usize,
    src_row_off: usize,
    tail_rows: usize,
    n: usize,
    w: &mut [f64],
    check_fast_window: bool,
) -> bool {
    with_fma(
        #[inline(always)]
        || {
            let mut r0 = 0_usize;
            while r0 < tail_rows {
                let len = (tail_rows - r0).min(DIRECT_WY_VT_ROW_BLK);
                let vr = v_row_off + r0;
                let sr = src_row_off + r0;

                let mut s0 = 0_usize;
                while s0 < n {
                    let s_end = (s0 + 8).min(n);
                    if check_fast_window {
                        let mut bad = 0_u64;
                        for c in s0..s_end {
                            bad |=
                                fast_window_bits(&src_data[c * src_cs + sr..c * src_cs + sr + len]);
                        }
                        if bad >> 63 != 0 {
                            return false;
                        }
                    }
                    let full_end = s0 + ((s_end - s0) & !3);

                    let mut j = 0_usize;
                    while j + 2 <= k {
                        let v0 = &v_data[j * v_cs + vr..j * v_cs + vr + len];
                        let v1 = &v_data[(j + 1) * v_cs + vr..(j + 1) * v_cs + vr + len];
                        let mut c0 = s0;
                        while c0 < full_end {
                            accum_vt_2x4(
                                v0,
                                v1,
                                &src_data[c0 * src_cs + sr..c0 * src_cs + sr + len],
                                &src_data[(c0 + 1) * src_cs + sr..(c0 + 1) * src_cs + sr + len],
                                &src_data[(c0 + 2) * src_cs + sr..(c0 + 2) * src_cs + sr + len],
                                &src_data[(c0 + 3) * src_cs + sr..(c0 + 3) * src_cs + sr + len],
                                w,
                                j,
                                c0,
                                n,
                            );
                            c0 += 4;
                        }
                        for c in full_end..s_end {
                            let s = &src_data[c * src_cs + sr..c * src_cs + sr + len];
                            accum_vt_2x1(v0, v1, s, w, j, c, n);
                        }
                        j += 2;
                    }
                    if j < k {
                        let v0 = &v_data[j * v_cs + vr..j * v_cs + vr + len];
                        let mut c0 = s0;
                        while c0 < full_end {
                            accum_vt_1x4(
                                v0,
                                &src_data[c0 * src_cs + sr..c0 * src_cs + sr + len],
                                &src_data[(c0 + 1) * src_cs + sr..(c0 + 1) * src_cs + sr + len],
                                &src_data[(c0 + 2) * src_cs + sr..(c0 + 2) * src_cs + sr + len],
                                &src_data[(c0 + 3) * src_cs + sr..(c0 + 3) * src_cs + sr + len],
                                w,
                                j,
                                c0,
                                n,
                            );
                            c0 += 4;
                        }
                        for c in full_end..s_end {
                            let s = &src_data[c * src_cs + sr..c * src_cs + sr + len];
                            accum_vt_1x1(v0, s, w, j, c, n);
                        }
                    }
                    s0 = s_end;
                }
                r0 += len;
            }
            true
        },
    )
}

#[inline(always)]
fn src_cols_w<const W: usize>(
    src_opt: Option<(&[f64], usize, usize)>,
    r0: usize,
    c0: usize,
    len: usize,
) -> Option<[&[f64]; W]> {
    let (sd, scs, sro) = src_opt?;
    let sr = sro + r0;
    Some(core::array::from_fn(
        #[inline(always)]
        |g| &sd[(c0 + g) * scs + sr..(c0 + g) * scs + sr + len],
    ))
}

#[inline(always)]
fn axpy_cols_4<const W: usize>(acc: &mut [[f64; 4]; W], x: [f64; 4], w_row: &[f64]) {
    for (acc_g, &wg) in acc.iter_mut().zip(w_row) {
        let nw = -wg;
        for (a, &xv) in acc_g.iter_mut().zip(&x) {
            *a = nw.mul_add(xv, *a);
        }
    }
}

#[inline(always)]
fn axpy_cols_rem<const W: usize>(acc: &mut [[f64; 4]; W], v: &[f64], w_row: &[f64], rem4: usize) {
    for (acc_g, &wg) in acc.iter_mut().zip(w_row) {
        let nw = -wg;
        for (a, &xv) in acc_g[..rem4].iter_mut().zip(v) {
            *a = nw.mul_add(xv, *a);
        }
    }
}

/// In-register `4`-row × `W`-col update `dst_cols[g] = src[g] - V[vr..vr+len, 0..k] * W[0..k, c0..c0+W]`
/// (or in-place `dst_cols[g] -= V * W` when `src_cols` is `None`).
///
/// Looping `ch in 0..full4` OUTER and `p0 in (0..k).step_by(2)` INNER holds `acc: [[f64; 4]; W]`
/// in hardware YMM registers across all `k` reflectors (`W = 8`: `8` acc + `2` `V` + `<= 2` `w`
/// = `12 <= 16` YMMs, `0` stack tile, `1x` `V` L2 stream, `8` independent FMA chains).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Inner 4xW AVX2+FMA register-resident kernel operates directly on disjoint column slices inside with_fma."
)]
fn update_cols_w<const W: usize>(
    v_data: &[f64],
    v_cs: usize,
    vr: usize,
    k: usize,
    src_cols: Option<[&[f64]; W]>,
    mut dst_cols: [&mut [f64]; W],
    len: usize,
    w: &[f64],
    n: usize,
    c0: usize,
) {
    let full4 = len / 4;
    let rem4 = len & 3;
    let tail_off = full4 * 4;

    for ch in 0..full4 {
        let row_off = ch * 4;
        let mut acc = [[0.0_f64; 4]; W];
        if let Some(srcs) = src_cols {
            for (acc_g, src_c) in acc.iter_mut().zip(srcs) {
                let s = &src_c[row_off..row_off + 4];
                *acc_g = [s[0], s[1], s[2], s[3]];
            }
        } else {
            for (acc_g, dst_c) in acc.iter_mut().zip(dst_cols.iter()) {
                let d = &dst_c[row_off..row_off + 4];
                *acc_g = [d[0], d[1], d[2], d[3]];
            }
        }

        let v_off = vr + row_off;
        let mut p0 = 0_usize;
        while p0 + 2 <= k {
            let v0 = &v_data[p0 * v_cs + v_off..p0 * v_cs + v_off + 4];
            let v1 = &v_data[(p0 + 1) * v_cs + v_off..(p0 + 1) * v_cs + v_off + 4];
            axpy_cols_4(
                &mut acc,
                [v0[0], v0[1], v0[2], v0[3]],
                &w[p0 * n + c0..p0 * n + c0 + W],
            );
            axpy_cols_4(
                &mut acc,
                [v1[0], v1[1], v1[2], v1[3]],
                &w[(p0 + 1) * n + c0..(p0 + 1) * n + c0 + W],
            );
            p0 += 2;
        }
        if p0 < k {
            let v0 = &v_data[p0 * v_cs + v_off..p0 * v_cs + v_off + 4];
            axpy_cols_4(
                &mut acc,
                [v0[0], v0[1], v0[2], v0[3]],
                &w[p0 * n + c0..p0 * n + c0 + W],
            );
        }

        for (dst_c, acc_g) in dst_cols.iter_mut().zip(&acc) {
            dst_c[row_off..row_off + 4].copy_from_slice(acc_g);
        }
    }

    if rem4 > 0 {
        let mut acc = [[0.0_f64; 4]; W];
        if let Some(srcs) = src_cols {
            for (acc_g, src_c) in acc.iter_mut().zip(srcs) {
                acc_g[..rem4].copy_from_slice(&src_c[tail_off..tail_off + rem4]);
            }
        } else {
            for (acc_g, dst_c) in acc.iter_mut().zip(dst_cols.iter()) {
                acc_g[..rem4].copy_from_slice(&dst_c[tail_off..tail_off + rem4]);
            }
        }

        let v_off = vr + tail_off;
        let mut p0 = 0_usize;
        while p0 + 2 <= k {
            let v0 = &v_data[p0 * v_cs + v_off..p0 * v_cs + v_off + rem4];
            let v1 = &v_data[(p0 + 1) * v_cs + v_off..(p0 + 1) * v_cs + v_off + rem4];
            axpy_cols_rem(&mut acc, v0, &w[p0 * n + c0..p0 * n + c0 + W], rem4);
            axpy_cols_rem(
                &mut acc,
                v1,
                &w[(p0 + 1) * n + c0..(p0 + 1) * n + c0 + W],
                rem4,
            );
            p0 += 2;
        }
        if p0 < k {
            let v0 = &v_data[p0 * v_cs + v_off..p0 * v_cs + v_off + rem4];
            axpy_cols_rem(&mut acc, v0, &w[p0 * n + c0..p0 * n + c0 + W], rem4);
        }

        for (dst_c, acc_g) in dst_cols.iter_mut().zip(&acc) {
            dst_c[tail_off..tail_off + rem4].copy_from_slice(&acc_g[..rem4]);
        }
    }
}

/// Apply `dst_tail = src_tail - V_tail * W` (when `src_opt` is `Some`) or
/// `dst_tail -= V_tail * W` (when `src_opt` is `None`) in `64`-row L1d-resident strips using
/// in-register `4`-row × `{8, 4, 2, 1}`-col updates (`0` stack tile, `1x` L2 `V` stream, single
/// write per output element).
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "Dedicated out-of-line AVX2/FMA kernel avoids bloating callers and guarantees inlining inside with_fma."
)]
fn update_tail_minus_vw_col_major(
    v_data: &[f64],
    v_cs: usize,
    v_row_off: usize,
    k: usize,
    src_opt: Option<(&[f64], usize, usize)>,
    dst: &mut MatMut<'_, f64>,
    dst_row_off: usize,
    tail_rows: usize,
    n: usize,
    w: &[f64],
) {
    with_fma(
        #[inline(always)]
        || {
            let mut r0 = 0_usize;
            while r0 < tail_rows {
                let len = (tail_rows - r0).min(DIRECT_WY_UPDATE_ROW_BLK);
                let vr = v_row_off + r0;
                let dr = dst_row_off + r0;

                let mut c0 = 0_usize;
                while c0 + 8 <= n {
                    let src8 = src_cols_w::<8>(src_opt, r0, c0, len);
                    let Ok((_, tail)) = dst.reborrow_mut().split_at_col_mut(c0) else {
                        return;
                    };
                    let Ok((mut left4, mut right4)) = tail.split_at_col_mut(4) else {
                        return;
                    };
                    let (Some([d0, d1, d2, d3]), Some([d4, d5, d6, d7])) = (
                        left4.col_slices_4_mut(dr, 0, len),
                        right4.col_slices_4_mut(dr, 0, len),
                    ) else {
                        return;
                    };
                    let cols8 = [d0, d1, d2, d3, d4, d5, d6, d7];
                    update_cols_w::<8>(v_data, v_cs, vr, k, src8, cols8, len, w, n, c0);
                    c0 += 8;
                }
                if c0 + 4 <= n {
                    let src4 = src_cols_w::<4>(src_opt, r0, c0, len);
                    let Some(cols4) = dst.col_slices_4_mut(dr, c0, len) else {
                        return;
                    };
                    update_cols_w::<4>(v_data, v_cs, vr, k, src4, cols4, len, w, n, c0);
                    c0 += 4;
                }
                if c0 + 2 <= n {
                    let src2 = src_cols_w::<2>(src_opt, r0, c0, len);
                    let Ok((_, tail)) = dst.reborrow_mut().split_at_col_mut(c0) else {
                        return;
                    };
                    let Ok((mut left1, mut right1)) = tail.split_at_col_mut(1) else {
                        return;
                    };
                    let (Some(d0), Some(d1)) = (
                        left1.col_slice_mut(dr, 0, len),
                        right1.col_slice_mut(dr, 0, len),
                    ) else {
                        return;
                    };
                    update_cols_w::<2>(v_data, v_cs, vr, k, src2, [d0, d1], len, w, n, c0);
                    c0 += 2;
                }
                if c0 < n {
                    let src1 = src_cols_w::<1>(src_opt, r0, c0, len);
                    let Some(d0) = dst.col_slice_mut(dr, c0, len) else {
                        return;
                    };
                    update_cols_w::<1>(v_data, v_cs, vr, k, src1, [d0], len, w, n, c0);
                }
                r0 += len;
            }
        },
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DirectApplyStatus {
    Applied,
    UnsupportedLayout,
    OutsideFastWindow,
}

/// Apply one compact-WY block `(v, t)` (`m x k`, `k x k`) to narrow column-major RHS (`1 <= n <= 16`).
/// When `src_opt` is `Some(src)`, computes `dst = (I - V op(T) V^T) src` without a separate copy;
/// when `check_fast_window` is `true`, validates `src` is inside the fast-apply window while it is
/// hot in L1d before writing a single element of `dst`.
pub(super) fn apply_block_direct_col_major(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    src_opt: Option<MatRef<'_, f64>>,
    mut dst: MatMut<'_, f64>,
    transpose: bool,
    check_fast_window: bool,
) -> DirectApplyStatus {
    let (m, k) = v.shape();
    let n = dst.ncols();
    if k == 0 || n == 0 || k > QR_NB || n > DIRECT_WY_MAX_NRHS {
        return DirectApplyStatus::UnsupportedLayout;
    }
    if !dst.is_col_major() || (m > 1 && dst.row_stride() != 1) {
        return DirectApplyStatus::UnsupportedLayout;
    }
    let Some((v_data, v_cs)) = v.try_strided_col_major() else {
        return DirectApplyStatus::UnsupportedLayout;
    };
    if dst.as_ref().try_strided_col_major().is_none() {
        return DirectApplyStatus::UnsupportedLayout;
    }
    let src_parts = match src_opt {
        Some(s) => match s.try_strided_col_major() {
            Some((sd, scs)) => Some((sd, scs)),
            None => return DirectApplyStatus::UnsupportedLayout,
        },
        None => None,
    };

    let mut w = [0.0_f64; QR_NB * DIRECT_WY_MAX_NRHS];
    let mut tmp = [0.0_f64; DIRECT_WY_MAX_NRHS];
    let tail_rows = m - k;

    // 1. W <- V1^T * src1 (+ fused fast-window check on top `k` rows when requested).
    {
        let (s_data, s_cs) = match src_parts {
            Some(parts) => parts,
            None => match dst.as_ref().try_strided_col_major() {
                Some(parts) => parts,
                None => return DirectApplyStatus::UnsupportedLayout,
            },
        };
        if check_fast_window {
            for c in 0..n {
                if !fast_apply_window_slice(&s_data[c * s_cs..c * s_cs + k]) {
                    return DirectApplyStatus::OutsideFastWindow;
                }
            }
        }
        with_fma(
            #[inline(always)]
            || {
                for c in 0..n {
                    let s_col = &s_data[c * s_cs..c * s_cs + k];
                    for r in 0..k {
                        w[r * n + c] = s_col[r];
                    }
                }
                let w_active = &mut w[..k * n];
                for r in 0..k {
                    let (head, tail) = w_active.split_at_mut((r + 1) * n);
                    let dst_row = &mut head[r * n..];
                    let v_col = &v_data[r * v_cs..r * v_cs + k];
                    wy_add_rows(
                        dst_row,
                        tail,
                        #[inline(always)]
                        |i| v_col[r + 1 + i],
                    );
                }
            },
        );
        if tail_rows > 0
            && !accum_vt_tail_col_major(
                v_data,
                v_cs,
                k,
                k,
                s_data,
                s_cs,
                k,
                tail_rows,
                n,
                &mut w[..k * n],
                check_fast_window,
            )
        {
            return DirectApplyStatus::OutsideFastWindow;
        }
    }

    // 2. W <- T^T * W (transpose) or T * W (no-transpose).
    let t_col_major = t.try_strided_col_major();
    with_fma(
        #[inline(always)]
        || {
            let tmp_n = &mut tmp[..n];
            let w_active = &mut w[..k * n];
            if transpose {
                if let Some((t_data, t_cs)) = t_col_major {
                    for r in (0..k).rev() {
                        tmp_n.fill(0.0);
                        let t_col = &t_data[r * t_cs..r * t_cs + r + 1];
                        wy_add_rows(
                            tmp_n,
                            &w_active[..(r + 1) * n],
                            #[inline(always)]
                            |p| t_col[p],
                        );
                        w_active[r * n..(r + 1) * n].copy_from_slice(tmp_n);
                    }
                } else {
                    for r in (0..k).rev() {
                        tmp_n.fill(0.0);
                        wy_add_rows(
                            tmp_n,
                            &w_active[..(r + 1) * n],
                            #[inline(always)]
                            |p| t[(p, r)],
                        );
                        w_active[r * n..(r + 1) * n].copy_from_slice(tmp_n);
                    }
                }
            } else if let Some((t_data, t_cs)) = t_col_major {
                for r in 0..k {
                    tmp_n.fill(0.0);
                    wy_add_rows(
                        tmp_n,
                        &w_active[r * n..],
                        #[inline(always)]
                        |p| t_data[(r + p) * t_cs + r],
                    );
                    w_active[r * n..(r + 1) * n].copy_from_slice(tmp_n);
                }
            } else {
                for r in 0..k {
                    tmp_n.fill(0.0);
                    wy_add_rows(
                        tmp_n,
                        &w_active[r * n..],
                        #[inline(always)]
                        |p| t[(r, r + p)],
                    );
                    w_active[r * n..(r + 1) * n].copy_from_slice(tmp_n);
                }
            }
        },
    );

    // 3. dst2 <- src2 - V2 * W (or dst2 -= V2 * W).
    if tail_rows > 0 {
        update_tail_minus_vw_col_major(
            v_data,
            v_cs,
            k,
            k,
            src_parts.map(|(sd, scs)| (sd, scs, k)),
            &mut dst,
            k,
            tail_rows,
            n,
            &w[..k * n],
        );
    }

    // 4. W <- V1 * W and dst1 <- src1 - W (or dst1 -= W).
    with_fma(
        #[inline(always)]
        || {
            let w_active = &mut w[..k * n];
            for r in (0..k).rev() {
                let (head, tail) = w_active.split_at_mut(r * n);
                wy_add_rows(
                    &mut tail[..n],
                    head,
                    #[inline(always)]
                    |p| v_data[p * v_cs + r],
                );
            }
            match src_parts {
                Some((src_data, src_cs)) => {
                    for c in 0..n {
                        let s_col = &src_data[c * src_cs..c * src_cs + k];
                        if let Some(d_col) = dst.col_slice_mut(0, c, k) {
                            for r in 0..k {
                                d_col[r] = s_col[r] - w[r * n + c];
                            }
                        }
                    }
                }
                None => {
                    for c in 0..n {
                        if let Some(d_col) = dst.col_slice_mut(0, c, k) {
                            for r in 0..k {
                                d_col[r] -= w[r * n + c];
                            }
                        }
                    }
                }
            }
        },
    );
    DirectApplyStatus::Applied
}

/// Build `t_out` (`nb x k`, `nb <= QR_NB`) directly from column-major `qr` without borrowing a
/// second [`Workspace`] (used when `t_factors` is not yet cached inside zero-allocation `*_into`
/// methods).
pub(super) fn populate_compact_wy_col_major_in_place(
    qr: MatRef<'_, f64>,
    taus: &[f64],
    mut t_out: MatMut<'_, f64>,
) -> Result<()> {
    let m = qr.nrows();
    let k = taus.len();
    let nb = t_out.nrows();
    let (v_flat, v_cs) = qr
        .try_strided_col_major()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal ColPivQr factor is not column-major".to_owned(),
        })?;
    let mut z_stack = [0.0_f64; QR_NB];

    let mut b0 = 0_usize;
    while b0 < k {
        let kb = (k - b0).min(nb);
        let mut t_blk = t_out.reborrow_mut().submatrix_mut(0, b0, kb, kb)?;
        let v_blk = qr.submatrix(b0, b0, m - b0, kb)?;
        let sub_m = m - b0;
        for (j, &tau_j) in taus[b0..b0 + kb].iter().enumerate() {
            for i in (j + 1)..kb {
                t_blk[(i, j)] = 0.0;
            }
            t_blk[(j, j)] = tau_j;
            if j == 0 {
                continue;
            }
            if tau_j == 0.0 {
                for r in 0..j {
                    t_blk[(r, j)] = 0.0;
                }
                continue;
            }
            let z = &mut z_stack[..j];
            for (r, zr) in z.iter_mut().enumerate() {
                *zr = -tau_j * v_flat[(b0 + r) * v_cs + b0 + j];
            }
            let tail_len = sub_m - j - 1;
            if tail_len > 0 {
                let v_bot_left = v_blk.submatrix(j + 1, 0, tail_len, j)?;
                let v_tail = &v_flat[(b0 + j) * v_cs + b0 + j + 1..(b0 + j) * v_cs + m];
                linearspan_blas::blas2::gemv_panel_into(
                    1.0,
                    z,
                    -tau_j,
                    v_bot_left.transpose(),
                    v_tail,
                )?;
            }
            with_fma(
                #[inline(always)]
                || {
                    for r in 0..j {
                        let mut sum = 0.0_f64;
                        for (c, &zc) in z.iter().enumerate().skip(r) {
                            sum = t_blk[(r, c)].mul_add(zc, sum);
                        }
                        t_blk[(r, j)] = sum;
                    }
                },
            );
        }
        b0 += kb;
    }
    Ok(())
}

/// Ordinary-window single-pass 4-way Householder reflector inside `with_fma`: computes
/// `(beta, tau)`, writes `beta` to `col[0]`, and scales `col[1..]` by `1 / (x0 - beta)`.
/// Falls back to [`householder_reflector`] whenever any entry exits `[2^-480, 2^480] U {0}`.
#[inline(always)]
fn ordinary_reflector_in_place(col: &mut [f64]) -> (f64, f64) {
    if col.is_empty() {
        return (0.0, 0.0);
    }
    if col.len() == 1 {
        return (col[0], 0.0);
    }
    let x0 = col[0];
    let b0 = x0.to_bits() & 0x7fff_ffff_ffff_ffff;
    let mut out_of_window = b0 != 0 && !(REFL_ORD_LO_BITS..=REFL_ORD_HI_BITS).contains(&b0);

    let tail = &col[1..];
    let (chunks, rem) = tail.as_chunks::<4>();
    let mut s = [0.0_f64; 4];
    for ch in chunks {
        for lane in 0..4 {
            let v = ch[lane];
            let bv = v.to_bits() & 0x7fff_ffff_ffff_ffff;
            out_of_window |= bv != 0 && !(REFL_ORD_LO_BITS..=REFL_ORD_HI_BITS).contains(&bv);
            s[lane] = v.mul_add(v, s[lane]);
        }
    }
    let mut rem_sq = 0.0_f64;
    for &v in rem {
        let bv = v.to_bits() & 0x7fff_ffff_ffff_ffff;
        out_of_window |= bv != 0 && !(REFL_ORD_LO_BITS..=REFL_ORD_HI_BITS).contains(&bv);
        rem_sq = v.mul_add(v, rem_sq);
    }
    if out_of_window {
        let (beta, tau) = householder_reflector(col);
        col[0] = beta;
        return (beta, tau);
    }
    let sigma = ((s[0] + s[1]) + (s[2] + s[3])) + rem_sq;
    if sigma == 0.0 {
        return (x0, 0.0);
    }
    let norm = x0.mul_add(x0, sigma).sqrt();
    let beta = -norm.copysign(x0);
    let v0 = x0 - beta;
    let tau = (beta - x0) / beta;
    let inv_scale = 1.0 / v0;
    if !beta.is_finite() || !tau.is_finite() || !inv_scale.is_finite() {
        let (b_fb, t_fb) = householder_reflector(col);
        col[0] = b_fb;
        return (b_fb, t_fb);
    }
    col[0] = beta;
    let (t_chunks, t_rem) = col[1..].as_chunks_mut::<4>();
    for ch in t_chunks {
        for v in ch.iter_mut() {
            *v *= inv_scale;
        }
    }
    for v in t_rem {
        *v *= inv_scale;
    }
    (beta, tau)
}

/// Apply `H = I - tau * [1; v_tail] * [1; v_tail]^T` from the left to 4 contiguous columns
/// `a0..a3` (`a_k.len() == 1 + v_tail.len()`), reading `v_tail` once per pass (dot + AXPY)
/// with 4-lane `[f64; 4]` reduction identical to the 1-column path (`0`-ULP `1T == NT`).
#[inline(always)]
fn apply_householder_4cols_inner(
    tau: f64,
    v_tail: &[f64],
    a0: &mut [f64],
    a1: &mut [f64],
    a2: &mut [f64],
    a3: &mut [f64],
) {
    let (cv, rv) = v_tail.as_chunks::<4>();
    let (c0, r0) = a0[1..].as_chunks::<4>();
    let (c1, r1) = a1[1..].as_chunks::<4>();
    let (c2, r2) = a2[1..].as_chunks::<4>();
    let (c3, r3) = a3[1..].as_chunks::<4>();
    let mut d0 = [0.0_f64; 4];
    let mut d1 = [0.0_f64; 4];
    let mut d2 = [0.0_f64; 4];
    let mut d3 = [0.0_f64; 4];
    for ((((vv, x0), x1), x2), x3) in cv.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
        for lane in 0..4 {
            let v = vv[lane];
            d0[lane] = v.mul_add(x0[lane], d0[lane]);
            d1[lane] = v.mul_add(x1[lane], d1[lane]);
            d2[lane] = v.mul_add(x2[lane], d2[lane]);
            d3[lane] = v.mul_add(x3[lane], d3[lane]);
        }
    }
    let mut rem0 = 0.0_f64;
    let mut rem1 = 0.0_f64;
    let mut rem2 = 0.0_f64;
    let mut rem3 = 0.0_f64;
    for ((((&v, &x0), &x1), &x2), &x3) in rv.iter().zip(r0).zip(r1).zip(r2).zip(r3) {
        rem0 = v.mul_add(x0, rem0);
        rem1 = v.mul_add(x1, rem1);
        rem2 = v.mul_add(x2, rem2);
        rem3 = v.mul_add(x3, rem3);
    }
    let co0 = tau * (a0[0] + (((d0[0] + d0[1]) + (d0[2] + d0[3])) + rem0));
    let co1 = tau * (a1[0] + (((d1[0] + d1[1]) + (d1[2] + d1[3])) + rem1));
    let co2 = tau * (a2[0] + (((d2[0] + d2[1]) + (d2[2] + d2[3])) + rem2));
    let co3 = tau * (a3[0] + (((d3[0] + d3[1]) + (d3[2] + d3[3])) + rem3));
    a0[0] -= co0;
    a1[0] -= co1;
    a2[0] -= co2;
    a3[0] -= co3;
    let n0 = -co0;
    let n1 = -co1;
    let n2 = -co2;
    let n3 = -co3;
    let (c0, r0) = a0[1..].as_chunks_mut::<4>();
    let (c1, r1) = a1[1..].as_chunks_mut::<4>();
    let (c2, r2) = a2[1..].as_chunks_mut::<4>();
    let (c3, r3) = a3[1..].as_chunks_mut::<4>();
    for ((((vv, x0), x1), x2), x3) in cv.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
        for lane in 0..4 {
            let v = vv[lane];
            x0[lane] = n0.mul_add(v, x0[lane]);
            x1[lane] = n1.mul_add(v, x1[lane]);
            x2[lane] = n2.mul_add(v, x2[lane]);
            x3[lane] = n3.mul_add(v, x3[lane]);
        }
    }
    for ((((&v, x0), x1), x2), x3) in rv.iter().zip(r0).zip(r1).zip(r2).zip(r3) {
        *x0 = n0.mul_add(v, *x0);
        *x1 = n1.mul_add(v, *x1);
        *x2 = n2.mul_add(v, *x2);
        *x3 = n3.mul_add(v, *x3);
    }
}

/// Apply `H = I - tau * [1; v_tail] * [1; v_tail]^T` to 1 contiguous column using the exact same
/// 4-lane `[f64; 4]` reduction tree as [`apply_householder_4cols_inner`].
#[inline(always)]
fn apply_householder_1col_inner(tau: f64, v_tail: &[f64], a0: &mut [f64]) {
    let (cv, rv) = v_tail.as_chunks::<4>();
    let (c0, r0) = a0[1..].as_chunks::<4>();
    let mut d0 = [0.0_f64; 4];
    for (vv, x0) in cv.iter().zip(c0) {
        for lane in 0..4 {
            d0[lane] = vv[lane].mul_add(x0[lane], d0[lane]);
        }
    }
    let mut rem0 = 0.0_f64;
    for (&v, &x0) in rv.iter().zip(r0) {
        rem0 = v.mul_add(x0, rem0);
    }
    let co0 = tau * (a0[0] + (((d0[0] + d0[1]) + (d0[2] + d0[3])) + rem0));
    a0[0] -= co0;
    let n0 = -co0;
    let (c0, r0) = a0[1..].as_chunks_mut::<4>();
    for (vv, x0) in cv.iter().zip(c0) {
        for lane in 0..4 {
            x0[lane] = n0.mul_add(vv[lane], x0[lane]);
        }
    }
    for (&v, x0) in rv.iter().zip(r0) {
        *x0 = n0.mul_add(v, *x0);
    }
}

/// Apply `H = I - tau * [1; v_tail] * [1; v_tail]^T` from the left to rows `row_off..` of
/// column-major `right` (`0` `ger_into` finiteness re-scans, `0`-ULP deterministic across column
/// partitions). Caller must already be inside `with_fma`.
#[inline(always)]
fn apply_householder_cols_inner(
    tau: f64,
    v_tail: &[f64],
    mut right: MatMut<'_, f64>,
    row_off: usize,
) -> Result<()> {
    let sub_rows = 1 + v_tail.len();
    let noncontig = || Error::InvalidInput {
        detail: "internal QR panel column is not contiguous".to_owned(),
    };
    while right.ncols() >= 4 {
        let (grp, rest) = right.split_at_col_mut(4)?;
        let (mut m0, r1) = grp.split_at_col_mut(1)?;
        let (mut m1, r2) = r1.split_at_col_mut(1)?;
        let (mut m2, mut m3) = r2.split_at_col_mut(1)?;
        let a0 = m0
            .col_slice_mut(row_off, 0, sub_rows)
            .ok_or_else(noncontig)?;
        let a1 = m1
            .col_slice_mut(row_off, 0, sub_rows)
            .ok_or_else(noncontig)?;
        let a2 = m2
            .col_slice_mut(row_off, 0, sub_rows)
            .ok_or_else(noncontig)?;
        let a3 = m3
            .col_slice_mut(row_off, 0, sub_rows)
            .ok_or_else(noncontig)?;
        apply_householder_4cols_inner(tau, v_tail, a0, a1, a2, a3);
        right = rest;
    }
    for c in 0..right.ncols() {
        let a0 = right
            .col_slice_mut(row_off, c, sub_rows)
            .ok_or_else(noncontig)?;
        apply_householder_1col_inner(tau, v_tail, a0);
    }
    Ok(())
}

/// Public-within-`qr` wrapper hoisting `with_fma` around [`apply_householder_cols_inner`] for
/// unblocked / tail column updates (`0` `ger_into` finiteness re-scans).
pub(super) fn apply_householder_cols_fma(
    tau: f64,
    v_tail: &[f64],
    right: MatMut<'_, f64>,
    row_off: usize,
) -> Result<()> {
    if tau == 0.0 || right.ncols() == 0 {
        return Ok(());
    }
    with_fma(
        #[inline(always)]
        || apply_householder_cols_inner(tau, v_tail, right, row_off),
    )
}

/// Factor a `rows x kb_micro` (`kb_micro <= NB_MICRO`) column-major micro-panel inside a single
/// `with_fma` dispatch and build its `kb_micro x kb_micro` stack upper-triangular compact-WY
/// factor `t_micro` (`t_micro[c * kb_micro + r]` = `T[r, c]`).
///
/// When `screen` is `Some((min_diag, max_diag, fast_ratio))`, aborts early returning `Ok(false)`
/// if any finished diagonal violates `*min_diag > fast_ratio * *max_diag`.
#[inline(always)]
fn factor_micro_panel_col_major_inner(
    mut panel: MatMut<'_, f64>,
    taus: &mut [f64],
    t_micro: Option<&mut [f64]>,
    mut screen: Option<(&mut f64, &mut f64, f64)>,
) -> Result<bool> {
    let rows = panel.nrows();
    let kb = taus.len();
    let noncontig = || Error::InvalidInput {
        detail: "internal QR micro-panel column is not contiguous".to_owned(),
    };
    for (j, tau_slot) in taus.iter_mut().enumerate() {
        let (mut left, right) = panel.reborrow_mut().split_at_col_mut(j + 1)?;
        let col_j = left.col_slice_mut(j, j, rows - j).ok_or_else(noncontig)?;
        let (beta, tau) = ordinary_reflector_in_place(col_j);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("QR micro-panel reflector failed at local column {j}"),
            });
        }
        if let Some((min_d, max_d, fast_ratio)) = screen.as_mut() {
            **max_d = max_d.max(beta.abs());
            **min_d = min_d.min(beta.abs());
            if **max_d == 0.0 || **min_d <= *fast_ratio * **max_d {
                return Ok(false);
            }
        }
        *tau_slot = tau;
        if tau != 0.0 && right.ncols() > 0 {
            apply_householder_cols_inner(tau, &col_j[1..], right, j)?;
        }
    }

    if let Some(t_buf) = t_micro
        && let Some((v_data, v_cs)) = panel.as_ref().try_strided_col_major()
    {
        t_buf[..kb * kb].fill(0.0);
        let mut z = [0.0_f64; NB_MICRO];
        for (j, &tau_j) in taus.iter().enumerate() {
            t_buf[j * kb + j] = tau_j;
            if j == 0 || tau_j == 0.0 {
                continue;
            }
            let vj = &v_data[j * v_cs..j * v_cs + rows];
            let vj_tail = &vj[j + 1..rows];
            for (r, zr) in z[..j].iter_mut().enumerate() {
                let vr = &v_data[r * v_cs..r * v_cs + rows];
                let (c_vr, r_vr) = vr[j + 1..rows].as_chunks::<4>();
                let (c_vj, r_vj) = vj_tail.as_chunks::<4>();
                let mut acc = [0.0_f64; 4];
                for (a, b) in c_vr.iter().zip(c_vj) {
                    for lane in 0..4 {
                        acc[lane] = a[lane].mul_add(b[lane], acc[lane]);
                    }
                }
                let mut dot = vr[j] + ((acc[0] + acc[1]) + (acc[2] + acc[3]));
                for (&a, &b) in r_vr.iter().zip(r_vj) {
                    dot = a.mul_add(b, dot);
                }
                *zr = -tau_j * dot;
            }
            for r in 0..j {
                let mut sum = 0.0_f64;
                for (c, &zc) in z[..j].iter().enumerate().skip(r) {
                    sum = t_buf[c * kb + r].mul_add(zc, sum);
                }
                t_buf[j * kb + r] = sum;
            }
        }
    }
    Ok(true)
}

/// Merge `T_11` (`b x b`, column-major in `t11[c * b + r]`) into `t_out` (`kb x kb`) by forming
/// `T[0..s, s..s+b] = -T[0..s, 0..s] * (V_0^T V_1) * T_11` and copying `T_11` into `T[s..s+b, s..s+b]`.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal recursive compact-WY T assembly operates directly on panel slices inside with_fma."
)]
fn merge_recursive_t_inner(
    v_data: &[f64],
    v_cs: usize,
    rows: usize,
    s: usize,
    b: usize,
    taus_1: &[f64],
    t11: &[f64],
    t_out: &mut MatMut<'_, f64>,
) {
    // Copy T_11 into T[s..s+b, s..s+b] and zero T[s..s+b, 0..s].
    for c in 0..b {
        for r in 0..=c {
            t_out[(s + r, s + c)] = t11[c * b + r];
        }
        for r in c + 1..b {
            t_out[(s + r, s + c)] = 0.0;
        }
    }
    if s == 0 {
        return;
    }
    for c in 0..s {
        for r in s..s + b {
            t_out[(r, c)] = 0.0;
        }
    }

    // M[r * b + c] = (V_0^T \hat{V}_1)_{r, c} for r in 0..s, c in 0..b.
    let mut m_buf = [0.0_f64; QR_NB * NB_MICRO];
    let tail_start = s + b;
    let tail_len = rows - tail_start;
    for r in 0..s {
        let vr = &v_data[r * v_cs..r * v_cs + rows];
        for c in 0..b {
            if taus_1[c] == 0.0 {
                m_buf[r * b + c] = 0.0;
                continue;
            }
            let vc = &v_data[(s + c) * v_cs..(s + c) * v_cs + rows];
            let mut sum = vr[s + c];
            for i in s + c + 1..tail_start {
                sum = vr[i].mul_add(vc[i], sum);
            }
            m_buf[r * b + c] = sum;
        }
    }
    if tail_len > 0 {
        // Accumulate dense tail V_0[s+b..rows, 0..s]^T * V_1[s+b..rows, 0..b] in L1-resident strips.
        let mut r0 = 0_usize;
        while r0 < tail_len {
            let len = (tail_len - r0).min(DIRECT_WY_VT_ROW_BLK);
            let off = tail_start + r0;
            let full_b = b & !3;
            let mut j = 0_usize;
            while j + 2 <= s {
                let v0 = &v_data[j * v_cs + off..j * v_cs + off + len];
                let v1 = &v_data[(j + 1) * v_cs + off..(j + 1) * v_cs + off + len];
                let mut c0 = 0_usize;
                while c0 < full_b {
                    accum_vt_2x4(
                        v0,
                        v1,
                        &v_data[(s + c0) * v_cs + off..(s + c0) * v_cs + off + len],
                        &v_data[(s + c0 + 1) * v_cs + off..(s + c0 + 1) * v_cs + off + len],
                        &v_data[(s + c0 + 2) * v_cs + off..(s + c0 + 2) * v_cs + off + len],
                        &v_data[(s + c0 + 3) * v_cs + off..(s + c0 + 3) * v_cs + off + len],
                        &mut m_buf[..s * b],
                        j,
                        c0,
                        b,
                    );
                    c0 += 4;
                }
                for c in full_b..b {
                    let vc = &v_data[(s + c) * v_cs + off..(s + c) * v_cs + off + len];
                    accum_vt_2x1(v0, v1, vc, &mut m_buf[..s * b], j, c, b);
                }
                j += 2;
            }
            if j < s {
                let v0 = &v_data[j * v_cs + off..j * v_cs + off + len];
                let mut c0 = 0_usize;
                while c0 < full_b {
                    accum_vt_1x4(
                        v0,
                        &v_data[(s + c0) * v_cs + off..(s + c0) * v_cs + off + len],
                        &v_data[(s + c0 + 1) * v_cs + off..(s + c0 + 1) * v_cs + off + len],
                        &v_data[(s + c0 + 2) * v_cs + off..(s + c0 + 2) * v_cs + off + len],
                        &v_data[(s + c0 + 3) * v_cs + off..(s + c0 + 3) * v_cs + off + len],
                        &mut m_buf[..s * b],
                        j,
                        c0,
                        b,
                    );
                    c0 += 4;
                }
                for c in full_b..b {
                    let vc = &v_data[(s + c) * v_cs + off..(s + c) * v_cs + off + len];
                    accum_vt_1x1(v0, vc, &mut m_buf[..s * b], j, c, b);
                }
            }
            r0 += len;
        }
    }

    // U[r * b + c] = -sum_{p=r..s} T_0[r, p] * M[p, c]
    let mut u_buf = [0.0_f64; QR_NB * NB_MICRO];
    for r in 0..s {
        for c in 0..b {
            let mut acc = 0.0_f64;
            for p in r..s {
                acc = t_out[(r, p)].mul_add(m_buf[p * b + c], acc);
            }
            u_buf[r * b + c] = -acc;
        }
    }

    // T[r, s + c] = sum_{p=0..=c} U[r, p] * T_11[p, c] (zero when tau_{s+c} == 0).
    for c in 0..b {
        if taus_1[c] == 0.0 {
            for r in 0..s {
                t_out[(r, s + c)] = 0.0;
            }
            continue;
        }
        for r in 0..s {
            let mut acc = 0.0_f64;
            for p in 0..=c {
                acc = u_buf[r * b + p].mul_add(t11[c * b + p], acc);
            }
            t_out[(r, s + c)] = acc;
        }
    }
}

/// Factor a column-major `rows x kb` (`kb <= QR_NB`) Householder panel in `NB_MICRO = 8`
/// sub-blocks using hoisted `with_fma` micro-panels, L1-tiled direct compact-WY intra-panel
/// updates (`<= 16`-col slabs), and recursive compact-WY `T` assembly (`0` `ger_into` finiteness
/// re-scans, `0` heap allocations, `0`-ULP deterministic across thread counts).
///
/// When `screen` is `Some((min_diag, max_diag, fast_ratio))`, aborts early returning `Ok(false)`
/// if any finished diagonal fails the unpivoted conditioning screen.
pub(super) fn factor_panel_and_t_col_major(
    mut panel: MatMut<'_, f64>,
    taus: &mut [f64],
    mut t_out: Option<MatMut<'_, f64>>,
    mut screen: Option<(&mut f64, &mut f64, f64)>,
) -> Result<bool> {
    let rows = panel.nrows();
    let kb = taus.len();
    if kb == 0 {
        return Ok(true);
    }
    debug_assert!(kb <= QR_NB);

    let mut t11_buf = [0.0_f64; NB_MICRO * NB_MICRO];
    let mut s = 0_usize;
    while s < kb {
        let b = (kb - s).min(NB_MICRO);
        let s_end = s + b;
        let need_t11 = t_out.is_some() || s_end < kb;
        let sub_rows = rows - s;
        let mut sub_panel = panel.reborrow_mut().submatrix_mut(s, s, sub_rows, kb - s)?;
        let (mut micro, mut rest) = sub_panel.reborrow_mut().split_at_col_mut(b)?;

        let accepted = with_fma(
            #[inline(always)]
            || {
                factor_micro_panel_col_major_inner(
                    micro.reborrow_mut(),
                    &mut taus[s..s_end],
                    need_t11.then_some(&mut t11_buf[..b * b]),
                    screen.as_mut().map(
                        #[inline(always)]
                        |(mn, mx, r)| (&mut **mn, &mut **mx, *r),
                    ),
                )
            },
        )?;
        if !accepted {
            return Ok(false);
        }

        if s_end < kb {
            let t11_ref = MatRef::from_col_major_slice(&t11_buf[..b * b], b, b)?;
            let rem_cols = kb - s_end;
            let mut c0 = 0_usize;
            while c0 < rem_cols {
                let slab = (rem_cols - c0).min(DIRECT_WY_MAX_NRHS);
                let mut slab_mut = rest.reborrow_mut().subcols_mut(c0, slab)?;
                let status = apply_block_direct_col_major(
                    micro.as_ref(),
                    t11_ref,
                    None,
                    slab_mut.reborrow_mut(),
                    true,
                    false,
                );
                if status != DirectApplyStatus::Applied {
                    // Fallback for any non-unit-stride view (unreachable for owned col-major QR).
                    for j in 0..b {
                        let tau = taus[s + j];
                        if tau != 0.0 {
                            let v_tail =
                                micro.as_ref().col(j)?.try_as_col_major_slice().ok_or_else(
                                    || Error::InvalidInput {
                                        detail: "internal QR micro-panel is not column-major"
                                            .to_owned(),
                                    },
                                )?;
                            apply_householder_cols_fma(
                                tau,
                                &v_tail[j + 1..],
                                slab_mut.reborrow_mut(),
                                j,
                            )?;
                        }
                    }
                }
                c0 += slab;
            }
        }

        if let Some(t_mat) = t_out.as_mut()
            && let Some((v_data, v_cs)) = panel.as_ref().try_strided_col_major()
        {
            with_fma(
                #[inline(always)]
                || {
                    merge_recursive_t_inner(
                        v_data,
                        v_cs,
                        rows,
                        s,
                        b,
                        &taus[s..s_end],
                        &t11_buf[..b * b],
                        t_mat,
                    );
                },
            );
        }

        s = s_end;
    }
    Ok(true)
}
