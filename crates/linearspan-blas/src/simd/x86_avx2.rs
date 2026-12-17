//! Quarantined `x86_64` AVX2+FMA BLIS register-tiled `8 x 6` microkernels (`gemm`, lower-triangle
//! `syrk`, fused `O(1)`-workspace `gram_xtwx`), small-matrix direct fast paths, and 4-YMM FMA
//! `dot` kernel.
//!
//! # Register Allocation (`MR = 8, NR = 6`, 16/16 YMM Registers)
//!
//! - `c00..c05`, `c10..c15`: `12` YMM accumulators (`2` vectors of `4 x f64` per column across `6`
//!   columns = `48` `f64` outputs held simultaneously in registers).
//! - `a0`, `a1`: `2` YMM registers streaming `8` contiguous `f64` rows from the packed `A`
//!   micro-panel (or directly from a column-major `A` slice on the small-matrix fast path).
//! - `b_even`, `b_odd`: `2` ping-pong YMM registers broadcasting scalar entries from the `B`
//!   micro-panel overlapped with `vfmadd231pd`.
//! - Total live vector state in the `K`-loop: `12 + 2 + 2 = 16` YMM registers (`0` stack spills).

#![allow(
    unsafe_code,
    reason = "Quarantined x86_64 AVX2+FMA register-tiled BLIS microkernels and FMA dot product audited against scalar mul_add oracles and Miri AVX2 strict provenance."
)]

use std::arch::x86_64::{
    __m128d, __m256d, _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_fmadd_pd, _mm_loadu_pd,
    _mm_mul_pd, _mm_set1_pd, _mm_storeu_pd, _mm_unpackhi_pd, _mm256_add_pd, _mm256_castpd256_pd128,
    _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute2f128_pd,
    _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use super::packing::{
    KC, MC, MICRO_KC, MR, NC, NR, blis_single_slab_scratch_elems, is_small_gemm,
    is_small_symmetric, mirror_lower_to_upper, pack_a_micro_8, pack_a_panel, pack_b_micro_6,
    pack_b_panel, pack_b_weighted_micro_6, pack_b_weighted_panel, packed_a_elems, packed_b_elems,
    scale_or_zero_mat,
};
#[cfg(feature = "rayon")]
use super::packing::{resolve_blis_par_slabs, run_blis_par_slabs};

/// Runtime check for `x86_64` AVX2 + FMA support (cached atomically by `std::arch`).
#[inline]
#[must_use]
pub(crate) fn has_avx2_fma() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// Unaligned 256-bit load of `4` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 4]` (32 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 32 bytes, and `_mm256_loadu_pd` imposes no
    // 32-byte alignment requirement; `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Unaligned 256-bit store of `4` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 4]` (32 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 32 bytes, and
    // `_mm256_storeu_pd` imposes no 32-byte alignment requirement; `avx2` is enabled.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

/// Unaligned 128-bit load of `2` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn loadu_pd2(src: &[f64; 2]) -> __m128d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 2]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 16 bytes, and `_mm_loadu_pd` imposes no 16-byte
    // alignment requirement; SSE2/AVX2 are enabled by `#[target_feature]`.
    unsafe { _mm_loadu_pd(ptr) }
}

/// Unaligned 128-bit store of `2` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn storeu_pd2(dst: &mut [f64; 2], vals: __m128d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 2]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `_mm_storeu_pd` imposes no 16-byte alignment requirement; SSE2/AVX2 are enabled.
    unsafe { _mm_storeu_pd(ptr, vals) }
}

/// 4-YMM unrolled (`16` `f64` per iteration) AVX2+FMA inner product.
///
/// Caller must ensure `a.len() == b.len()`.
#[target_feature(enable = "avx2,fma")]
fn dot_avx2_fma(a: &[f64], b: &[f64]) -> f64 {
    let (quads_a, tail_a) = a.as_chunks::<16>();
    let (quads_b, tail_b) = b.as_chunks::<16>();

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();

    for (qa, qb) in quads_a.iter().zip(quads_b.iter()) {
        let (ca, _) = qa.as_chunks::<4>();
        let (cb, _) = qb.as_chunks::<4>();
        acc0 = _mm256_fmadd_pd(loadu_pd4(&ca[0]), loadu_pd4(&cb[0]), acc0);
        acc1 = _mm256_fmadd_pd(loadu_pd4(&ca[1]), loadu_pd4(&cb[1]), acc1);
        acc2 = _mm256_fmadd_pd(loadu_pd4(&ca[2]), loadu_pd4(&cb[2]), acc2);
        acc3 = _mm256_fmadd_pd(loadu_pd4(&ca[3]), loadu_pd4(&cb[3]), acc3);
    }

    let (vecs_a, rem_a) = tail_a.as_chunks::<4>();
    let (vecs_b, rem_b) = tail_b.as_chunks::<4>();
    for (va, vb) in vecs_a.iter().zip(vecs_b.iter()) {
        acc0 = _mm256_fmadd_pd(loadu_pd4(va), loadu_pd4(vb), acc0);
    }

    let sum01 = _mm256_add_pd(acc0, acc1);
    let sum23 = _mm256_add_pd(acc2, acc3);
    let sum256 = _mm256_add_pd(sum01, sum23);

    let lo128 = _mm256_castpd256_pd128(sum256);
    let hi128 = _mm256_extractf128_pd::<1>(sum256);
    let sum128 = _mm_add_pd(lo128, hi128);
    let shuf = _mm_unpackhi_pd(sum128, sum128);
    let total = _mm_cvtsd_f64(_mm_add_sd(sum128, shuf));

    let mut rem = 0.0_f64;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        rem = x.mul_add(y, rem);
    }
    total + rem
}

/// Dispatch entry for `dot` when AVX2+FMA is available at runtime.
#[inline]
#[must_use]
pub(crate) fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
    debug_assert!(has_avx2_fma());
    // SAFETY: Caller verified `has_avx2_fma()` via runtime CPU feature detection.
    unsafe { dot_avx2_fma(a, b) }
}

/// `12`-YMM register accumulator tile representing an `8 x 6` column-major block of `f64`s.
#[derive(Clone, Copy)]
struct Acc8x6 {
    c00: __m256d,
    c10: __m256d,
    c01: __m256d,
    c11: __m256d,
    c02: __m256d,
    c12: __m256d,
    c03: __m256d,
    c13: __m256d,
    c04: __m256d,
    c14: __m256d,
    c05: __m256d,
    c15: __m256d,
}

impl Acc8x6 {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn zero() -> Self {
        let z = _mm256_setzero_pd();
        Self {
            c00: z,
            c10: z,
            c01: z,
            c11: z,
            c02: z,
            c12: z,
            c03: z,
            c13: z,
            c04: z,
            c14: z,
            c05: z,
            c15: z,
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn to_cols(self) -> [[f64; MR]; NR] {
        let mut out = [[0.0_f64; MR]; NR];
        let store_col = |dst: &mut [f64; MR], top: __m256d, bot: __m256d| {
            let (chunks, _) = dst.as_chunks_mut::<4>();
            storeu_pd4(&mut chunks[0], top);
            storeu_pd4(&mut chunks[1], bot);
        };
        store_col(&mut out[0], self.c00, self.c10);
        store_col(&mut out[1], self.c01, self.c11);
        store_col(&mut out[2], self.c02, self.c12);
        store_col(&mut out[3], self.c03, self.c13);
        store_col(&mut out[4], self.c04, self.c14);
        store_col(&mut out[5], self.c05, self.c15);
        out
    }
}

/// Single rank-1 outer product update `C_8x6 += a_8 * b_6^T` using strictly `12 + 2 + 2 = 16`
/// YMM registers (`a0, a1` + ping-pong `b_even, b_odd`).
macro_rules! rank1_update_8x6 {
    (
        $c00:ident, $c10:ident, $c01:ident, $c11:ident, $c02:ident, $c12:ident,
        $c03:ident, $c13:ident, $c04:ident, $c14:ident, $c05:ident, $c15:ident,
        $a_lo:expr, $a_hi:expr,
        $b0:expr, $b1:expr, $b2:expr, $b3:expr, $b4:expr, $b5:expr
    ) => {{
        let a0 = loadu_pd4($a_lo);
        let a1 = loadu_pd4($a_hi);

        let mut b_even = _mm256_set1_pd($b0);
        let mut b_odd = _mm256_set1_pd($b1);
        $c00 = _mm256_fmadd_pd(a0, b_even, $c00);
        $c10 = _mm256_fmadd_pd(a1, b_even, $c10);

        b_even = _mm256_set1_pd($b2);
        $c01 = _mm256_fmadd_pd(a0, b_odd, $c01);
        $c11 = _mm256_fmadd_pd(a1, b_odd, $c11);

        b_odd = _mm256_set1_pd($b3);
        $c02 = _mm256_fmadd_pd(a0, b_even, $c02);
        $c12 = _mm256_fmadd_pd(a1, b_even, $c12);

        b_even = _mm256_set1_pd($b4);
        $c03 = _mm256_fmadd_pd(a0, b_odd, $c03);
        $c13 = _mm256_fmadd_pd(a1, b_odd, $c13);

        b_odd = _mm256_set1_pd($b5);
        $c04 = _mm256_fmadd_pd(a0, b_even, $c04);
        $c14 = _mm256_fmadd_pd(a1, b_even, $c14);

        $c05 = _mm256_fmadd_pd(a0, b_odd, $c05);
        $c15 = _mm256_fmadd_pd(a1, b_odd, $c15);
    }};
}

/// Register-tiled `8 x 6` AVX2+FMA microkernel over packed `pa` (`8 * kc`) and `pb` (`6 * kc`),
/// unrolled 4x along `K` with zero register spills.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accumulate_8x6_packed(acc: Acc8x6, pa: &[f64], pb: &[f64]) -> Acc8x6 {
    let Acc8x6 {
        mut c00,
        mut c10,
        mut c01,
        mut c11,
        mut c02,
        mut c12,
        mut c03,
        mut c13,
        mut c04,
        mut c14,
        mut c05,
        mut c15,
    } = acc;

    let (a_panels, _) = pa.as_chunks::<MR>();
    let (b_panels, _) = pb.as_chunks::<NR>();
    let (a_quads, a_rem) = a_panels.as_chunks::<4>();
    let (b_quads, b_rem) = b_panels.as_chunks::<4>();

    for (aq, bq) in a_quads.iter().zip(b_quads.iter()) {
        let (a0_chunks, _) = aq[0].as_chunks::<4>();
        rank1_update_8x6!(
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
            &a0_chunks[0],
            &a0_chunks[1],
            bq[0][0],
            bq[0][1],
            bq[0][2],
            bq[0][3],
            bq[0][4],
            bq[0][5]
        );

        let (a1_chunks, _) = aq[1].as_chunks::<4>();
        rank1_update_8x6!(
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
            &a1_chunks[0],
            &a1_chunks[1],
            bq[1][0],
            bq[1][1],
            bq[1][2],
            bq[1][3],
            bq[1][4],
            bq[1][5]
        );

        let (a2_chunks, _) = aq[2].as_chunks::<4>();
        rank1_update_8x6!(
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
            &a2_chunks[0],
            &a2_chunks[1],
            bq[2][0],
            bq[2][1],
            bq[2][2],
            bq[2][3],
            bq[2][4],
            bq[2][5]
        );

        let (a3_chunks, _) = aq[3].as_chunks::<4>();
        rank1_update_8x6!(
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
            &a3_chunks[0],
            &a3_chunks[1],
            bq[3][0],
            bq[3][1],
            bq[3][2],
            bq[3][3],
            bq[3][4],
            bq[3][5]
        );
    }

    for (ak, bk) in a_rem.iter().zip(b_rem.iter()) {
        let (a_chunks, _) = ak.as_chunks::<4>();
        rank1_update_8x6!(
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
            &a_chunks[0],
            &a_chunks[1],
            bk[0],
            bk[1],
            bk[2],
            bk[3],
            bk[4],
            bk[5]
        );
    }

    Acc8x6 {
        c00,
        c10,
        c01,
        c11,
        c02,
        c12,
        c03,
        c13,
        c04,
        c14,
        c05,
        c15,
    }
}

/// Zero-pack direct `8 x 6` AVX2+FMA microkernel for small matrices when `a` is packed
/// column-major (`mr_tile == 8`) and `b` is packed column-major or row-major (`nr_tile == 6`).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn try_compute_8x6_direct_full(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    i_base: usize,
    j_base: usize,
    p0: usize,
    kc: usize,
) -> Option<Acc8x6> {
    let a_flat = a.try_as_col_major_slice()?;
    let lda = a.nrows();

    let Acc8x6 {
        mut c00,
        mut c10,
        mut c01,
        mut c11,
        mut c02,
        mut c12,
        mut c03,
        mut c13,
        mut c04,
        mut c14,
        mut c05,
        mut c15,
    } = Acc8x6::zero();

    if let Some(b_flat) = b.try_as_col_major_slice() {
        let ldb = b.nrows();
        let bc0 = &b_flat[(j_base) * ldb + p0..(j_base) * ldb + p0 + kc];
        let bc1 = &b_flat[(j_base + 1) * ldb + p0..(j_base + 1) * ldb + p0 + kc];
        let bc2 = &b_flat[(j_base + 2) * ldb + p0..(j_base + 2) * ldb + p0 + kc];
        let bc3 = &b_flat[(j_base + 3) * ldb + p0..(j_base + 3) * ldb + p0 + kc];
        let bc4 = &b_flat[(j_base + 4) * ldb + p0..(j_base + 4) * ldb + p0 + kc];
        let bc5 = &b_flat[(j_base + 5) * ldb + p0..(j_base + 5) * ldb + p0 + kc];

        for p in 0..kc {
            let a_off = (p0 + p) * lda + i_base;
            let (a_chunks, _) = a_flat[a_off..a_off + MR].as_chunks::<4>();
            rank1_update_8x6!(
                c00,
                c10,
                c01,
                c11,
                c02,
                c12,
                c03,
                c13,
                c04,
                c14,
                c05,
                c15,
                &a_chunks[0],
                &a_chunks[1],
                bc0[p],
                bc1[p],
                bc2[p],
                bc3[p],
                bc4[p],
                bc5[p]
            );
        }
        return Some(Acc8x6 {
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
        });
    }

    if let Some(b_flat) = b.try_as_row_major_slice() {
        let ldb = b.ncols();
        for p in 0..kc {
            let a_off = (p0 + p) * lda + i_base;
            let b_off = (p0 + p) * ldb + j_base;
            let (a_chunks, _) = a_flat[a_off..a_off + MR].as_chunks::<4>();
            let bk = &b_flat[b_off..b_off + NR];
            rank1_update_8x6!(
                c00,
                c10,
                c01,
                c11,
                c02,
                c12,
                c03,
                c13,
                c04,
                c14,
                c05,
                c15,
                &a_chunks[0],
                &a_chunks[1],
                bk[0],
                bk[1],
                bk[2],
                bk[3],
                bk[4],
                bk[5]
            );
        }
        return Some(Acc8x6 {
            c00,
            c10,
            c01,
            c11,
            c02,
            c12,
            c03,
            c13,
            c04,
            c14,
            c05,
            c15,
        });
    }

    None
}

/// Vectorized column-major writeback of a single `8`-row column pair `(top, bot)` into `col_slice`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_col8_avx2(
    col_slice: &mut [f64],
    top: __m256d,
    bot: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
    first_k: bool,
) {
    let (chunks, _) = col_slice[..MR].as_chunks_mut::<4>();
    if first_k && beta == 0.0 {
        storeu_pd4(&mut chunks[0], _mm256_mul_pd(alpha_v, top));
        storeu_pd4(&mut chunks[1], _mm256_mul_pd(alpha_v, bot));
    } else if first_k && beta != 1.0 {
        let old0 = loadu_pd4(&chunks[0]);
        let old1 = loadu_pd4(&chunks[1]);
        storeu_pd4(
            &mut chunks[0],
            _mm256_fmadd_pd(alpha_v, top, _mm256_mul_pd(beta_v, old0)),
        );
        storeu_pd4(
            &mut chunks[1],
            _mm256_fmadd_pd(alpha_v, bot, _mm256_mul_pd(beta_v, old1)),
        );
    } else {
        let old0 = loadu_pd4(&chunks[0]);
        let old1 = loadu_pd4(&chunks[1]);
        storeu_pd4(&mut chunks[0], _mm256_fmadd_pd(alpha_v, top, old0));
        storeu_pd4(&mut chunks[1], _mm256_fmadd_pd(alpha_v, bot, old1));
    }
}

/// In-register transpose of `6` column vectors (`4` rows each) into `4` contiguous `6`-element
/// row pairs `(__m256d, __m128d)` with zero stack traffic.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_4x6_half(
    col0: __m256d,
    col1: __m256d,
    col2: __m256d,
    col3: __m256d,
    col4: __m256d,
    col5: __m256d,
) -> [(__m256d, __m128d); 4] {
    let t0 = _mm256_unpacklo_pd(col0, col1);
    let t1 = _mm256_unpackhi_pd(col0, col1);
    let t2 = _mm256_unpacklo_pd(col2, col3);
    let t3 = _mm256_unpackhi_pd(col2, col3);

    let r0_4 = _mm256_permute2f128_pd::<0x20>(t0, t2);
    let r1_4 = _mm256_permute2f128_pd::<0x20>(t1, t3);
    let r2_4 = _mm256_permute2f128_pd::<0x31>(t0, t2);
    let r3_4 = _mm256_permute2f128_pd::<0x31>(t1, t3);

    let u0 = _mm256_unpacklo_pd(col4, col5);
    let u1 = _mm256_unpackhi_pd(col4, col5);

    let r0_2 = _mm256_castpd256_pd128(u0);
    let r1_2 = _mm256_castpd256_pd128(u1);
    let r2_2 = _mm256_extractf128_pd::<1>(u0);
    let r3_2 = _mm256_extractf128_pd::<1>(u1);

    [(r0_4, r0_2), (r1_4, r1_2), (r2_4, r2_2), (r3_4, r3_2)]
}

/// Vectorized row-major writeback of a single `6`-column row `(left4, right2)` into `row_slice`.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-level vector epilogue keeps broadcast constants in registers."
)]
fn commit_row6_avx2(
    row_slice: &mut [f64],
    left4: __m256d,
    right2: __m128d,
    alpha_v4: __m256d,
    beta_v4: __m256d,
    alpha_v2: __m128d,
    beta_v2: __m128d,
    beta: f64,
    first_k: bool,
) {
    let (head, tail) = row_slice[..NR].split_at_mut(4);
    let (c4, _) = head.as_chunks_mut::<4>();
    let (c2, _) = tail.as_chunks_mut::<2>();
    if first_k && beta == 0.0 {
        storeu_pd4(&mut c4[0], _mm256_mul_pd(alpha_v4, left4));
        storeu_pd2(&mut c2[0], _mm_mul_pd(alpha_v2, right2));
    } else if first_k && beta != 1.0 {
        let old4 = loadu_pd4(&c4[0]);
        let old2 = loadu_pd2(&c2[0]);
        storeu_pd4(
            &mut c4[0],
            _mm256_fmadd_pd(alpha_v4, left4, _mm256_mul_pd(beta_v4, old4)),
        );
        storeu_pd2(
            &mut c2[0],
            _mm_fmadd_pd(alpha_v2, right2, _mm_mul_pd(beta_v2, old2)),
        );
    } else {
        let old4 = loadu_pd4(&c4[0]);
        let old2 = loadu_pd2(&c2[0]);
        storeu_pd4(&mut c4[0], _mm256_fmadd_pd(alpha_v4, left4, old4));
        storeu_pd2(&mut c2[0], _mm_fmadd_pd(alpha_v2, right2, old2));
    }
}

/// Scalar single-element FMA commit matching `blas3::gemm::commit_entry` bit-for-bit.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_scalar_entry(slot: &mut f64, val: f64, alpha: f64, beta: f64, first_k: bool) {
    if first_k && beta == 0.0 {
        *slot = alpha * val;
    } else if first_k && beta != 1.0 {
        *slot = alpha.mul_add(val, beta * *slot);
    } else {
        *slot = alpha.mul_add(val, *slot);
    }
}

/// Commit a `(mr_tile x nr_tile)` (`<= 8 x 6`) accumulator tile into `c[i_base.., j_base..]`.
///
/// Uses full 256-bit vectorized writebacks on both contiguous/strided column-major `C` and
/// in-register transposed row-major `C` whenever `mr_tile == 8 && nr_tile == 6`, falling back
/// cleanly on boundary remainder tiles or non-unit-strided views.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal microkernel epilogue avoids extra struct indirection in hot loops."
)]
fn commit_tile_rect_8x6(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    if mr_tile == MR && nr_tile == NR {
        let alpha_v4 = _mm256_set1_pd(alpha);
        let beta_v4 = _mm256_set1_pd(beta);
        let cols_ymm = [
            (acc.c00, acc.c10),
            (acc.c01, acc.c11),
            (acc.c02, acc.c12),
            (acc.c03, acc.c13),
            (acc.c04, acc.c14),
            (acc.c05, acc.c15),
        ];

        // Fast Path 1a: Packed column-major C.
        let ldc_rows = c.nrows();
        if let Some(flat) = c.try_as_col_major_slice_mut() {
            for (dj, &(top, bot)) in cols_ymm.iter().enumerate() {
                let off = (j_base + dj) * ldc_rows + i_base;
                commit_col8_avx2(
                    &mut flat[off..off + MR],
                    top,
                    bot,
                    alpha_v4,
                    beta_v4,
                    beta,
                    first_k,
                );
            }
            return;
        }

        // Fast Path 1b: Strided column-major submatrix of C (`row_stride == 1`).
        if c.row_stride() == 1 {
            let mut all_ok = true;
            for (dj, &(top, bot)) in cols_ymm.iter().enumerate() {
                if let Ok(mut col_v) = c.reborrow_mut().submatrix_mut(i_base, j_base + dj, MR, 1)
                    && let Some(col_s) = col_v.try_as_col_major_slice_mut()
                {
                    commit_col8_avx2(col_s, top, bot, alpha_v4, beta_v4, beta, first_k);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }

        // Fast Path 2a: Packed row-major C via 100% in-register 8x6 transpose.
        let ldc_cols = c.ncols();
        if let Some(flat) = c.try_as_row_major_slice_mut() {
            let alpha_v2 = _mm_set1_pd(alpha);
            let beta_v2 = _mm_set1_pd(beta);
            let top_rows = transpose_4x6_half(acc.c00, acc.c01, acc.c02, acc.c03, acc.c04, acc.c05);
            let bot_rows = transpose_4x6_half(acc.c10, acc.c11, acc.c12, acc.c13, acc.c14, acc.c15);
            for (di, &(l4, r2)) in top_rows.iter().enumerate() {
                let off = (i_base + di) * ldc_cols + j_base;
                commit_row6_avx2(
                    &mut flat[off..off + NR],
                    l4,
                    r2,
                    alpha_v4,
                    beta_v4,
                    alpha_v2,
                    beta_v2,
                    beta,
                    first_k,
                );
            }
            for (di, &(l4, r2)) in bot_rows.iter().enumerate() {
                let off = (i_base + 4 + di) * ldc_cols + j_base;
                commit_row6_avx2(
                    &mut flat[off..off + NR],
                    l4,
                    r2,
                    alpha_v4,
                    beta_v4,
                    alpha_v2,
                    beta_v2,
                    beta,
                    first_k,
                );
            }
            return;
        }

        // Fast Path 2b: Strided row-major submatrix of C (`col_stride == 1`).
        if c.col_stride() == 1 {
            let alpha_v2 = _mm_set1_pd(alpha);
            let beta_v2 = _mm_set1_pd(beta);
            let top_rows = transpose_4x6_half(acc.c00, acc.c01, acc.c02, acc.c03, acc.c04, acc.c05);
            let bot_rows = transpose_4x6_half(acc.c10, acc.c11, acc.c12, acc.c13, acc.c14, acc.c15);
            let mut all_ok = true;
            for (di, &(l4, r2)) in top_rows.iter().chain(bot_rows.iter()).enumerate() {
                if let Ok(mut row_v) = c.reborrow_mut().submatrix_mut(i_base + di, j_base, 1, NR)
                    && let Some(row_s) = row_v.try_as_row_major_slice_mut()
                {
                    commit_row6_avx2(
                        row_s, l4, r2, alpha_v4, beta_v4, alpha_v2, beta_v2, beta, first_k,
                    );
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }
    }

    // Remainder / arbitrary strided fallback.
    let cols = acc.to_cols();
    for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
        for (di, &val) in col_vals.iter().enumerate().take(mr_tile) {
            commit_scalar_entry(
                &mut c[(i_base + di, j_base + dj)],
                val,
                alpha,
                beta,
                first_k,
            );
        }
    }
}

/// Commit only the lower-triangle (`global_i >= global_j`) entries of an `8 x 6` accumulator
/// tile into `c[i_base.., j_base..]`. Strictly-below-diagonal full `8 x 6` tiles automatically
/// delegate to [`commit_tile_rect_8x6`] for full vectorized writeback.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle microkernel epilogue avoids extra struct allocation."
)]
fn commit_tile_lower_8x6(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_offset: usize,
    col_offset: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: Acc8x6,
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let gi0 = row_offset + i_base;
    let gj0 = col_offset + j_base;
    if gi0 >= gj0 + nr_tile - 1 {
        commit_tile_rect_8x6(
            c, i_base, j_base, mr_tile, nr_tile, acc, alpha, beta, first_k,
        );
        return;
    }
    let cols = acc.to_cols();
    for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
        let gj = gj0 + dj;
        for (di, &val) in col_vals.iter().enumerate().take(mr_tile) {
            if gi0 + di >= gj {
                commit_scalar_entry(
                    &mut c[(i_base + di, j_base + dj)],
                    val,
                    alpha,
                    beta,
                    first_k,
                );
            }
        }
    }
}

/// Small-matrix direct/stack-micro-tiled AVX2+FMA GEMM kernel over an output slab `c_slab`,
/// bypassing `Workspace` allocation and full panel packing while maintaining 0-ULP equivalence
/// with [`gemm_slab_packed_avx2_fma`].
#[target_feature(enable = "avx2,fma")]
fn gemm_slab_small_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c_slab, beta);
        return;
    }

    let mut a_micro = [0.0_f64; MR * MICRO_KC];
    let mut b_micro = [0.0_f64; NR * MICRO_KC];

    let mut p0 = 0_usize;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let first_k = p0 == 0;

        let mut jr = 0_usize;
        while jr < n {
            let nr_tile = (n - jr).min(NR);
            let mut ir = 0_usize;
            while ir < m {
                let mr_tile = (m - ir).min(MR);

                let acc = if mr_tile == MR
                    && nr_tile == NR
                    && let Some(direct_acc) =
                        try_compute_8x6_direct_full(a, b, row_off + ir, col_off + jr, p0, kc)
                {
                    direct_acc
                } else {
                    let mut tile_acc = Acc8x6::zero();
                    let mut sub_p = 0_usize;
                    while sub_p < kc {
                        let sub_kc = (kc - sub_p).min(MICRO_KC);
                        pack_a_micro_8(
                            a,
                            row_off + ir,
                            mr_tile,
                            p0 + sub_p,
                            sub_kc,
                            &mut a_micro[..MR * sub_kc],
                        );
                        pack_b_micro_6(
                            b,
                            p0 + sub_p,
                            sub_kc,
                            col_off + jr,
                            nr_tile,
                            &mut b_micro[..NR * sub_kc],
                        );
                        tile_acc = accumulate_8x6_packed(
                            tile_acc,
                            &a_micro[..MR * sub_kc],
                            &b_micro[..NR * sub_kc],
                        );
                        sub_p += sub_kc;
                    }
                    tile_acc
                };

                commit_tile_rect_8x6(
                    &mut c_slab,
                    ir,
                    jr,
                    mr_tile,
                    nr_tile,
                    acc,
                    alpha,
                    beta,
                    first_k,
                );
                ir += MR;
            }
            jr += NR;
        }
        p0 += kc;
    }
}

/// Full BLIS cache-blocked (`NC -> KC -> MC -> NR -> MR`) AVX2+FMA GEMM over a single slab.
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal BLIS slab driver keeps hot parameters in registers with zero allocation."
)]
fn gemm_slab_packed_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c_slab, beta);
        return;
    }

    let max_mc = m.min(MC);
    let max_nc = n.min(NC);
    let max_kc = k.min(KC);
    let pa_cap = packed_a_elems(max_mc, max_kc);
    let pb_cap = packed_b_elems(max_nc, max_kc);
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(NC);
        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            pack_b_panel(b, p0, kc, col_off + j0, nc, pack_b);

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(MC);
                pack_a_panel(a, row_off + i0, mc, p0, kc, pack_a);

                let b_step = NR * kc;
                let a_step = MR * kc;
                let mut jr = 0_usize;
                let mut b_strip = 0_usize;
                while jr < nc {
                    let nr_tile = (nc - jr).min(NR);
                    let pb = &pack_b[b_strip..b_strip + b_step];

                    let mut ir = 0_usize;
                    let mut a_strip = 0_usize;
                    while ir < mc {
                        let mr_tile = (mc - ir).min(MR);
                        let pa = &pack_a[a_strip..a_strip + a_step];
                        let acc = accumulate_8x6_packed(Acc8x6::zero(), pa, pb);
                        commit_tile_rect_8x6(
                            &mut c_slab,
                            i0 + ir,
                            j0 + jr,
                            mr_tile,
                            nr_tile,
                            acc,
                            alpha,
                            beta,
                            first_k,
                        );
                        ir += MR;
                        a_strip += a_step;
                    }
                    jr += NR;
                    b_strip += b_step;
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

/// Small-matrix lower-triangle AVX2+FMA kernel for `syrk` and `gram_xtwx` bypassing `Workspace`.
#[target_feature(enable = "avx2,fma")]
fn symmetric_lower_small_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    k: usize,
    pack_a_micro: impl Fn(usize, usize, usize, usize, &mut [f64]),
    pack_b_micro: impl Fn(usize, usize, usize, usize, &mut [f64]),
) {
    let n = c_slab.nrows();
    if n == 0 || k == 0 {
        return;
    }

    let mut a_micro = [0.0_f64; MR * MICRO_KC];
    let mut b_micro = [0.0_f64; NR * MICRO_KC];

    let mut p0 = 0_usize;
    while p0 < k {
        let kc = (k - p0).min(KC);
        let first_k = p0 == 0;

        let mut jr = 0_usize;
        while jr < n {
            let nr_tile = (n - jr).min(NR);
            let mut ir = (jr / MR) * MR;
            while ir < n {
                let mr_tile = (n - ir).min(MR);
                if ir + mr_tile > jr {
                    let mut tile_acc = Acc8x6::zero();
                    let mut sub_p = 0_usize;
                    while sub_p < kc {
                        let sub_kc = (kc - sub_p).min(MICRO_KC);
                        pack_a_micro(ir, mr_tile, p0 + sub_p, sub_kc, &mut a_micro[..MR * sub_kc]);
                        pack_b_micro(jr, nr_tile, p0 + sub_p, sub_kc, &mut b_micro[..NR * sub_kc]);
                        tile_acc = accumulate_8x6_packed(
                            tile_acc,
                            &a_micro[..MR * sub_kc],
                            &b_micro[..NR * sub_kc],
                        );
                        sub_p += sub_kc;
                    }
                    commit_tile_lower_8x6(
                        &mut c_slab,
                        ir,
                        jr,
                        0,
                        0,
                        mr_tile,
                        nr_tile,
                        tile_acc,
                        alpha,
                        beta,
                        first_k,
                    );
                }
                ir += MR;
            }
            jr += NR;
        }
        p0 += kc;
    }
}

/// Full BLIS cache-blocked lower-triangle (`global_i >= global_j`) AVX2+FMA kernel serving
/// both `syrk` and fused `gram_xtwx` (~2x fewer FLOPs by skipping all upper-triangle blocks
/// and micro-tiles).
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal lower-triangle BLIS slab kernel keeps hot parameters in registers."
)]
fn symmetric_lower_slab_packed_avx2_fma(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    k: usize,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
    pack_a_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
    pack_b_fn: impl Fn(usize, usize, usize, usize, &mut [f64]),
) {
    let m = c_slab.nrows();
    let n = c_slab.ncols();
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let max_mc = m.min(MC);
    let max_nc = n.min(NC);
    let max_kc = k.min(KC);
    let pa_cap = packed_a_elems(max_mc, max_kc);
    let pb_cap = packed_b_elems(max_nc, max_kc);
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(NC);
        let gj_block_start = col_off + j0;
        if row_off + m <= gj_block_start {
            break;
        }

        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(KC);
            let first_k = p0 == 0;
            pack_b_fn(gj_block_start, nc, p0, kc, pack_b);

            let b_step = NR * kc;
            let a_step = MR * kc;
            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(MC);
                let gi_block_end = row_off + i0 + mc;
                if gi_block_end <= gj_block_start {
                    i0 += mc;
                    continue;
                }
                pack_a_fn(row_off + i0, mc, p0, kc, pack_a);

                let mut jr = 0_usize;
                let mut b_strip = 0_usize;
                while jr < nc {
                    let nr_tile = (nc - jr).min(NR);
                    let gj_tile = gj_block_start + jr;
                    if gi_block_end <= gj_tile {
                        break;
                    }
                    let pb = &pack_b[b_strip..b_strip + b_step];

                    let mut ir = 0_usize;
                    let mut a_strip = 0_usize;
                    while ir < mc {
                        let mr_tile = (mc - ir).min(MR);
                        if row_off + i0 + ir + mr_tile > gj_tile {
                            let pa = &pack_a[a_strip..a_strip + a_step];
                            let acc = accumulate_8x6_packed(Acc8x6::zero(), pa, pb);
                            commit_tile_lower_8x6(
                                &mut c_slab,
                                i0 + ir,
                                j0 + jr,
                                row_off,
                                col_off,
                                mr_tile,
                                nr_tile,
                                acc,
                                alpha,
                                beta,
                                first_k,
                            );
                        }
                        ir += MR;
                        a_strip += a_step;
                    }
                    jr += NR;
                    b_strip += b_step;
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

/// Dispatch entry for `gemm_dispatch_with_frame` when AVX2+FMA is available at runtime.
pub(crate) fn gemm_avx2_with_frame(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let m = c.nrows();
    let n = c.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c, beta);
        return Ok(());
    }

    // Decide small-matrix direct path once on global `(m, n, k)` before any parallel split.
    let use_small = is_small_gemm(m, n, k);

    #[cfg(feature = "rayon")]
    {
        let split_cols = c.is_col_major();
        let split_rows = !split_cols && c.is_row_major();
        let split_dim = if split_cols {
            n
        } else if split_rows {
            m
        } else {
            0
        };
        let num_slabs = resolve_blis_par_slabs(m, n, k, par, split_dim);
        if num_slabs > 1 {
            let per_slab = if use_small {
                0
            } else {
                blis_single_slab_scratch_elems(m, n, k)
            };
            return run_blis_par_slabs(
                c,
                par,
                num_slabs,
                per_slab,
                frame,
                |c_part, r_off, c_off, s| {
                    if use_small {
                        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
                        unsafe {
                            gemm_slab_small_avx2_fma(beta, c_part, alpha, a, b, r_off, c_off);
                        }
                    } else {
                        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
                        unsafe {
                            gemm_slab_packed_avx2_fma(beta, c_part, alpha, a, b, r_off, c_off, s);
                        }
                    }
                },
            );
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    if use_small {
        let _ = frame;
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            gemm_slab_small_avx2_fma(beta, c, alpha, a, b, 0, 0);
        }
        return Ok(());
    }

    let per_slab = blis_single_slab_scratch_elems(m, n, k);
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
    unsafe {
        gemm_slab_packed_avx2_fma(beta, c, alpha, a, b, 0, 0, scratch);
    }
    Ok(())
}

/// Dispatch entry for `gemm_dispatch` when AVX2+FMA is available at runtime.
pub(crate) fn gemm_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let m = c.nrows();
    let n = c.ncols();
    let k = a.ncols();
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_mat(c, beta);
        return Ok(());
    }

    // Bypass Workspace completely on the small-matrix sequential path (0 heap allocs even cold!).
    if is_small_gemm(m, n, k) {
        #[cfg(feature = "rayon")]
        {
            let split_dim = if c.is_col_major() {
                n
            } else if c.is_row_major() {
                m
            } else {
                0
            };
            if resolve_blis_par_slabs(m, n, k, par, split_dim) > 1 {
                let frame = ws.try_scope(0)?;
                return gemm_avx2_with_frame(beta, c, alpha, a, b, par, frame);
            }
        }
        #[cfg(not(feature = "rayon"))]
        let _ = (par, ws);

        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            gemm_slab_small_avx2_fma(beta, c, alpha, a, b, 0, 0);
        }
        return Ok(());
    }

    let bytes = crate::blas3::gemm_workspace_bytes(m, n, k, par)?;
    let frame = ws.try_scope(bytes)?;
    gemm_avx2_with_frame(beta, c, alpha, a, b, par, frame)
}

/// Shared parallel/sequential driver running a packed BLIS lower-triangle AVX2+FMA kernel
/// and mirroring the lower triangle to exact bitwise symmetry.
fn run_symmetric_lower_packed(
    mut out: MatMut<'_, f64>,
    k: usize,
    par: Par,
    ws: &mut Workspace,
    slab_fn: impl Fn(MatMut<'_, f64>, usize, usize, &mut [f64]) + Sync,
) -> Result<()> {
    let n = out.nrows();
    #[cfg(feature = "rayon")]
    {
        let split_dim = if out.is_col_major() || out.is_row_major() {
            n
        } else {
            0
        };
        let num_slabs = resolve_blis_par_slabs(n, n, k, par, split_dim);
        if num_slabs > 1 {
            let per_slab = blis_single_slab_scratch_elems(n, n, k);
            let bytes = Workspace::bytes_for::<f64>(per_slab * num_slabs)?;
            let frame = ws.try_scope(bytes)?;
            run_blis_par_slabs(out.reborrow_mut(), par, num_slabs, per_slab, frame, slab_fn)?;
            mirror_lower_to_upper(&mut out);
            return Ok(());
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    let per_slab = blis_single_slab_scratch_elems(n, n, k);
    let bytes = Workspace::bytes_for::<f64>(per_slab)?;
    let frame = ws.try_scope(bytes)?;
    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    slab_fn(out.reborrow_mut(), 0, 0, scratch);
    mirror_lower_to_upper(&mut out);
    Ok(())
}

/// Dispatch entry for `syrk_dispatch` ($C \leftarrow \beta C + \alpha A A^\top$, bitwise symmetric)
/// when AVX2+FMA is available at runtime.
pub(crate) fn syrk_avx2(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let n = c.nrows();
    let k = a.ncols();
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            c.fill(0.0);
        } else {
            for j in 0..n {
                c[(j, j)] *= beta;
                for i in (j + 1)..n {
                    let v = c[(i, j)] * beta;
                    c[(i, j)] = v;
                    c[(j, i)] = v;
                }
            }
        }
        return Ok(());
    }

    if is_small_symmetric(n, k) {
        let a_t = a.transpose();
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_small_avx2_fma(
                beta,
                c.reborrow_mut(),
                alpha,
                k,
                |r0, mr, p0, kc, dst| pack_a_micro_8(a, r0, mr, p0, kc, dst),
                |c0, nr, p0, kc, dst| pack_b_micro_6(a_t, p0, kc, c0, nr, dst),
            );
        }
        mirror_lower_to_upper(&mut c);
        return Ok(());
    }

    let a_t = a.transpose();
    run_symmetric_lower_packed(c, k, par, ws, |c_part, r_off, c_off, scratch| {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                beta,
                c_part,
                alpha,
                k,
                r_off,
                c_off,
                scratch,
                |r0, mc, p0, kc, dst| pack_a_panel(a, r0, mc, p0, kc, dst),
                |c0, nc, p0, kc, dst| pack_b_panel(a_t, p0, kc, c0, nc, dst),
            );
        }
    })
}

/// Dispatch entry for `gram_xtwx_dispatch` ($\text{out} \leftarrow X^\top \operatorname{diag}(w) X$,
/// fused weighted packing, `O(1)` workspace in `n`, signed weights, bitwise symmetric) when
/// AVX2+FMA is available at runtime.
pub(crate) fn gram_xtwx_avx2(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx2_fma());
    let p = out.nrows();
    let n = x.nrows();
    if p == 0 {
        return Ok(());
    }
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let x_t = x.transpose();
    if p.saturating_mul(p).saturating_mul(n) <= super::packing::SMALL_MNK_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_small_avx2_fma(
                0.0,
                out.reborrow_mut(),
                1.0,
                n,
                |r0, mr, t0, kc, dst| pack_a_micro_8(x_t, r0, mr, t0, kc, dst),
                |c0, nr, t0, kc, dst| pack_b_weighted_micro_6(x, weights, t0, kc, c0, nr, dst),
            );
        }
        mirror_lower_to_upper(&mut out);
        return Ok(());
    }

    run_symmetric_lower_packed(out, n, par, ws, |o_part, r_off, c_off, scratch| {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                0.0,
                o_part,
                1.0,
                n,
                r_off,
                c_off,
                scratch,
                |r0, mc, t0, kc, dst| pack_a_panel(x_t, r0, mc, t0, kc, dst),
                |c0, nc, t0, kc, dst| pack_b_weighted_panel(x, weights, t0, kc, c0, nc, dst),
            );
        }
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatMut, MatRef, Par, Workspace};

    use super::{
        dot_avx2, gemm_avx2, gemm_slab_packed_avx2_fma, gemm_slab_small_avx2_fma, gram_xtwx_avx2,
        has_avx2_fma, syrk_avx2,
    };
    use crate::blas3::{gemm_scalar_into, gram_xtwx_scalar_into, syrk_scalar_into};
    use crate::simd::dot_scalar_4way;
    use crate::simd::packing::blis_single_slab_scratch_elems;

    fn assert_bitwise_symmetric(m: MatRef<'_, f64>) {
        assert_eq!(m.nrows(), m.ncols());
        for i in 0..m.nrows() {
            for j in (i + 1)..m.ncols() {
                assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "asymmetry at ({i}, {j})"
                );
            }
        }
    }

    fn assert_oracle_parity(got: MatRef<'_, f64>, oracle: MatRef<'_, f64>, k: usize, ctx: &str) {
        assert_eq!(got.shape(), oracle.shape(), "{ctx}: shape mismatch");
        let scale_tol = ((k.max(1) as f64) * f64::EPSILON) * 4.0;
        for i in 0..got.nrows() {
            for j in 0..got.ncols() {
                let g = got[(i, j)];
                let r = oracle[(i, j)];
                if r.is_nan() {
                    assert!(g.is_nan(), "{ctx} ({i},{j}): expected NaN, got {g}");
                    continue;
                }
                if r.is_infinite() {
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "{ctx} ({i},{j}): inf mismatch got={g} ref={r}"
                    );
                    continue;
                }
                let diff = (g - r).abs();
                let bound = scale_tol * r.abs().max(1.0);
                assert!(
                    diff <= bound || g.to_bits() == r.to_bits(),
                    "{ctx} ({i},{j}): got={g:e} ref={r:e} diff={diff:e} > bound={bound:e}"
                );
            }
        }
    }

    #[test]
    fn dot_avx2_fma_matches_scalar_mul_add_oracle_across_tails_alignments_and_ieee_specials() {
        if !has_avx2_fma() {
            return;
        }

        let max_len = if cfg!(miri) { 37 } else { 135 };
        let mut raw_a = vec![0.0_f64; max_len + 8];
        let mut raw_b = vec![0.0_f64; max_len + 8];
        for (i, slot) in raw_a.iter_mut().enumerate() {
            *slot = ((i * 17 + 3) % 41) as f64 * 0.125 - 2.375;
        }
        for (i, slot) in raw_b.iter_mut().enumerate() {
            *slot = ((i * 13 + 7) % 37) as f64 * 0.0625 - 1.125;
        }

        for off_a in [0_usize, 1, 3] {
            for off_b in [0_usize, 2, 5] {
                for len in 0..=max_len {
                    let a = &raw_a[off_a..off_a + len];
                    let b = &raw_b[off_b..off_b + len];
                    let got = dot_avx2(a, b);
                    let want = dot_scalar_4way(a, b);
                    let tol = (len.max(1) as f64) * f64::EPSILON * want.abs().max(1.0) * 4.0;
                    assert!(
                        (got - want).abs() <= tol,
                        "dot mismatch len={len} off=({off_a},{off_b}): got={got} want={want}"
                    );
                }
            }
        }

        // Subnormals, ±0.0, extreme scales, ±Inf, NaN.
        let sub = f64::from_bits(3);
        let a_sub = [sub; 19];
        let b_sub = [2.0_f64; 19];
        assert_eq!(
            dot_avx2(&a_sub, &b_sub).to_bits(),
            dot_scalar_4way(&a_sub, &b_sub).to_bits()
        );

        let a_zero = [-0.0_f64; 17];
        let b_pos = [1.0_f64; 17];
        assert_eq!(dot_avx2(&a_zero, &b_pos), 0.0);

        for scale in [1.0e-150_f64, 1.0e150_f64] {
            let a_sc: Vec<f64> = (0..23).map(|i| (i as f64 - 11.0) * scale).collect();
            let b_sc: Vec<f64> = (0..23).map(|i| ((i % 5) as f64 - 2.0) * 0.5).collect();
            let got = dot_avx2(&a_sc, &b_sc);
            let want = dot_scalar_4way(&a_sc, &b_sc);
            assert!((got - want).abs() <= 1e-13 * want.abs().max(scale));
        }

        let mut a_inf = [1.0_f64; 19];
        a_inf[11] = f64::NEG_INFINITY;
        assert_eq!(dot_avx2(&a_inf, &[2.0; 19]), f64::NEG_INFINITY);

        let mut a_nan = [1.0_f64; 19];
        a_nan[18] = f64::NAN;
        assert!(dot_avx2(&a_nan, &[2.0; 19]).is_nan());
    }

    #[test]
    fn gemm_avx2_matches_scalar_oracle_across_0_to_67_remainders_and_direct_equals_packed_0_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();

        #[cfg(not(miri))]
        let dims: Vec<(usize, usize, usize)> = {
            let mut v = Vec::new();
            // Sweep all m in 0..=67 with coprime k and n spanning every MR=8 and NR=6 remainder.
            for m in 0..=67 {
                let n = (m * 5 + 3) % 68;
                let k = (m * 7 + 11) % 68;
                v.push((m, n, k));
            }
            // Exhaustive (m % 8) x (n % 6) remainder grid around full + partial tiles.
            for m in 1..=17 {
                for n in 1..=13 {
                    v.push((m, n, 19));
                }
            }
            v
        };
        #[cfg(miri)]
        let dims: Vec<(usize, usize, usize)> = vec![
            (0, 5, 4),
            (5, 0, 4),
            (5, 6, 0),
            (1, 1, 1),
            (7, 5, 9),
            (8, 6, 16),
            (9, 7, 17),
            (15, 11, 13),
            (16, 12, 16),
            (17, 13, 19),
            (25, 19, 21),
        ];

        for (idx, &(m, n, k)) in dims.iter().enumerate() {
            let a_cm = Mat::from_fn(m, k, |i, j| {
                (((i * 7 + j * 11 + idx) % 29) as f64 - 14.0) * 0.125
            });
            let b_cm = Mat::from_fn(k, n, |i, j| {
                (((i * 13 + j * 5 + idx) % 31) as f64 - 15.0) * 0.0625
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();

            let av = if idx % 2 == 0 {
                a_cm.as_ref()
            } else {
                a_rm.as_ref()
            };
            let bv = if idx % 3 == 0 {
                b_cm.as_ref()
            } else {
                b_rm.as_ref()
            };

            let (alpha, beta) = match idx % 4 {
                0 => (1.0, 0.0),
                1 => (1.5, -0.5),
                2 => (-0.75, 1.0),
                _ => (2.0, 0.0),
            };

            let init_val = if beta == 0.0 { f64::NAN } else { 0.375 };
            let mut c_got = if idx % 2 == 0 {
                Mat::from_fn(m, n, |_, _| init_val)
            } else {
                Mat::from_fn_row_major(m, n, |_, _| init_val)
            };
            let mut c_ref = c_got.clone();

            gemm_avx2(beta, c_got.as_mut(), alpha, av, bv, Par::Seq, &mut ws).unwrap();
            gemm_scalar_into(beta, c_ref.as_mut(), alpha, av, bv, Par::Seq, &mut ws).unwrap();
            assert_oracle_parity(
                c_got.as_ref(),
                c_ref.as_ref(),
                k,
                &format!("gemm ({m}x{n}x{k})"),
            );
        }

        // Verify 0-ULP bit-for-bit identity between small-matrix direct path and packed BLIS path!
        for &(m, n, k) in &[(8, 6, 15), (13, 11, 19), (16, 12, 17)] {
            let a = Mat::from_fn(m, k, |i, j| ((i * 5 + j * 3) as f64) * 0.1 - 0.9);
            let b_cm = Mat::from_fn(k, n, |i, j| ((i * 7 + j * 2) as f64) * 0.1 - 0.7);
            let b_rm = b_cm.to_row_major();
            let mut scratch = vec![0.0_f64; blis_single_slab_scratch_elems(m, n, k)];

            for bv in [b_cm.as_ref(), b_rm.as_ref()] {
                for row_major_c in [false, true] {
                    let mut c_direct = if row_major_c {
                        Mat::from_fn_row_major(m, n, |i, j| (i + j) as f64 * 0.25)
                    } else {
                        Mat::from_fn(m, n, |i, j| (i + j) as f64 * 0.25)
                    };
                    let mut c_packed = c_direct.clone();
                    // SAFETY: `has_avx2_fma()` checked at top of test.
                    unsafe {
                        gemm_slab_small_avx2_fma(
                            -0.5,
                            c_direct.as_mut(),
                            1.25,
                            a.as_ref(),
                            bv,
                            0,
                            0,
                        );
                    }
                    // SAFETY: `has_avx2_fma()` checked at top of test.
                    unsafe {
                        gemm_slab_packed_avx2_fma(
                            -0.5,
                            c_packed.as_mut(),
                            1.25,
                            a.as_ref(),
                            bv,
                            0,
                            0,
                            &mut scratch,
                        );
                    }
                    for i in 0..m {
                        for j in 0..n {
                            assert_eq!(
                                c_direct[(i, j)].to_bits(),
                                c_packed[(i, j)].to_bits(),
                                "direct vs packed mismatch at ({i},{j}) for ({m},{n},{k})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_syrk_and_gram_xtwx_cover_layouts_strided_views_medium_packed_and_extreme_ieee() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();

        // Medium multi-block packed dimensions (spans multiple MC/KC/NC panels in both native & Miri).
        let (m, n, k) = if cfg!(miri) {
            (35, 29, 33)
        } else {
            (139, 131, 275)
        };

        let mut a_pad = Mat::from_fn(m + 4, k + 4, |_, _| f64::NAN);
        let mut b_pad = Mat::from_fn_row_major(k + 4, n + 4, |_, _| f64::NAN);
        for i in 0..m {
            for p in 0..k {
                a_pad[(i + 2, p + 1)] = (((i * 11 + p * 3) % 37) as f64 - 18.0) * 0.05;
            }
        }
        for p in 0..k {
            for j in 0..n {
                b_pad[(p + 1, j + 2)] = (((p * 7 + j * 13) % 41) as f64 - 20.0) * 0.04;
            }
        }
        let a_sub = a_pad.as_ref().submatrix(2, 1, m, k).unwrap();
        let b_sub = b_pad.as_ref().submatrix(1, 2, k, n).unwrap();

        // Strided col-major C, strided row-major C, and non-unit strided C (stride 2).
        let mut c_cm_pad = Mat::from_fn(m + 3, n + 3, |_, _| f64::NAN);
        let mut c_rm_pad = Mat::from_fn_row_major(m + 3, n + 3, |_, _| f64::NAN);
        let mut c_ref = Mat::from_fn(m, n, |_, _| f64::NAN);

        {
            let c_cm_sub = c_cm_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap();
            gemm_avx2(0.0, c_cm_sub, 1.25, a_sub, b_sub, Par::Seq, &mut ws).unwrap();
        }
        {
            let c_rm_sub = c_rm_pad.as_mut().submatrix_mut(1, 1, m, n).unwrap();
            gemm_avx2(0.0, c_rm_sub, 1.25, a_sub, b_sub, Par::Seq, &mut ws).unwrap();
        }
        gemm_scalar_into(0.0, c_ref.as_mut(), 1.25, a_sub, b_sub, Par::Seq, &mut ws).unwrap();

        assert_oracle_parity(
            c_cm_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
            c_ref.as_ref(),
            k,
            "strided col-major packed gemm",
        );
        assert_oracle_parity(
            c_rm_pad.as_ref().submatrix(1, 1, m, n).unwrap(),
            c_ref.as_ref(),
            k,
            "strided row-major packed gemm",
        );

        // Non-unit strided C fallback (`row_stride = 2`).
        let (sm, sn, sk) = (11, 9, 13);
        let sa = Mat::from_fn(sm, sk, |i, j| (i + j) as f64 * 0.25 - 1.0);
        let sb = Mat::from_fn(sk, sn, |i, j| (i * 2 + j) as f64 * 0.125 - 0.5);
        let mut s_buf = vec![1.0_f64; 2 * sm * 2 * sn];
        {
            let sc = MatMut::from_strided_slice_mut(&mut s_buf, sm, sn, 2, 2 * sm).unwrap();
            gemm_avx2(0.5, sc, -1.5, sa.as_ref(), sb.as_ref(), Par::Seq, &mut ws).unwrap();
        }
        let mut s_ref = Mat::from_fn(sm, sn, |_, _| 1.0);
        gemm_scalar_into(
            0.5,
            s_ref.as_mut(),
            -1.5,
            sa.as_ref(),
            sb.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        let sc_ref = MatRef::from_strided_slice(&s_buf, sm, sn, 2, 2 * sm).unwrap();
        assert_oracle_parity(sc_ref, s_ref.as_ref(), sk, "non-unit strided C");

        // SYRK & fused weighted Gram across small + medium packed dimensions & signed weights.
        let syrk_dims: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 4), (7, 5), (15, 19), (27, 21)]
        } else {
            &[(0, 4), (7, 5), (16, 13), (67, 53), (149, 133)]
        };
        for &(dim, depth) in syrk_dims {
            let x = Mat::from_fn(depth, dim, |i, j| {
                (((i * 9 + j * 5) % 23) as f64 - 11.0) * 0.08
            });
            let x_rm = x.to_row_major();
            let weights: Vec<f64> = (0..depth).map(|t| ((t % 11) as f64 - 5.0) * 0.35).collect();

            let mut s_got_cm = Mat::from_fn(dim, dim, |i, j| (i.min(j) + 1) as f64 * 0.25);
            let mut s_got_rm = s_got_cm.to_row_major();
            let mut s_ref = s_got_cm.clone();

            syrk_avx2(
                -0.5,
                s_got_cm.as_mut(),
                1.25,
                x.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syrk_avx2(
                -0.5,
                s_got_rm.as_mut(),
                1.25,
                x_rm.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syrk_scalar_into(
                -0.5,
                s_ref.as_mut(),
                1.25,
                x.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            assert_bitwise_symmetric(s_got_cm.as_ref());
            assert_bitwise_symmetric(s_got_rm.as_ref());
            assert_oracle_parity(s_got_cm.as_ref(), s_ref.as_ref(), depth, "syrk cm");
            assert_oracle_parity(s_got_rm.as_ref(), s_ref.as_ref(), depth, "syrk rm");

            let mut gw_cm = Mat::from_fn(dim, dim, |_, _| f64::NAN);
            let mut gw_rm = Mat::from_fn_row_major(dim, dim, |_, _| f64::NAN);
            let mut gw_ref = Mat::from_fn(dim, dim, |_, _| f64::NAN);

            gram_xtwx_avx2(gw_cm.as_mut(), x.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
            gram_xtwx_avx2(gw_rm.as_mut(), x_rm.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
            gram_xtwx_scalar_into(gw_ref.as_mut(), x.as_ref(), &weights, Par::Seq, &mut ws)
                .unwrap();

            assert_bitwise_symmetric(gw_cm.as_ref());
            assert_bitwise_symmetric(gw_rm.as_ref());
            assert_oracle_parity(gw_cm.as_ref(), gw_ref.as_ref(), depth, "gram_xtwx cm");
            assert_oracle_parity(gw_rm.as_ref(), gw_ref.as_ref(), depth, "gram_xtwx rm");
        }

        // Extreme scales (1e-200, 1e200, subnormals, ±0.0, ±Inf, NaN) without padded-lane bleed.
        for scale in [f64::from_bits(5), 1.0e-200_f64, 1.0e200_f64] {
            let ea = Mat::from_fn(9, 11, |i, j| ((i as f64) - 4.0) * scale + (j as f64) * 0.0);
            let eb = Mat::from_fn(11, 7, |i, j| ((i + j) % 5) as f64 * 0.5);
            let mut eg = Mat::from_fn(9, 7, |_, _| f64::NAN);
            let mut er = Mat::from_fn(9, 7, |_, _| f64::NAN);
            gemm_avx2(
                0.0,
                eg.as_mut(),
                1.0,
                ea.as_ref(),
                eb.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_scalar_into(
                0.0,
                er.as_mut(),
                1.0,
                ea.as_ref(),
                eb.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            for i in 0..9 {
                for j in 0..7 {
                    assert_eq!(eg[(i, j)].to_bits(), er[(i, j)].to_bits());
                }
            }
        }

        // Active ±Inf and NaN in remainder tiles must NOT corrupt neighboring active lanes via 0*Inf.
        let mut inf_a = Mat::from_fn(3, 5, |i, j| (i + j + 1) as f64);
        inf_a[(0, 2)] = f64::INFINITY;
        inf_a[(2, 4)] = f64::NAN;
        let inf_b = Mat::from_fn(5, 4, |i, j| (i + j + 1) as f64);
        let mut inf_got = Mat::zeros(3, 4);
        let mut inf_ref = Mat::zeros(3, 4);
        gemm_avx2(
            0.0,
            inf_got.as_mut(),
            1.0,
            inf_a.as_ref(),
            inf_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        gemm_scalar_into(
            0.0,
            inf_ref.as_mut(),
            1.0,
            inf_a.as_ref(),
            inf_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_oracle_parity(inf_got.as_ref(), inf_ref.as_ref(), 5, "inf/nan remainder");
    }

    #[test]
    fn avx2_par_seq_matches_par_auto_and_par_threads_zero_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();
        let (m, n, k) = if cfg!(miri) {
            (27, 25, 21)
        } else {
            (133, 127, 263)
        };
        let a = Mat::from_fn(m, k, |i, j| (((i * 7 + j * 3) % 29) as f64 - 14.0) * 0.05);
        let b = Mat::from_fn(k, n, |i, j| (((i * 5 + j * 11) % 31) as f64 - 15.0) * 0.04);
        let w: Vec<f64> = (0..m).map(|i| ((i % 9) as f64 - 4.0) * 0.3).collect();

        for row_major in [false, true] {
            let mut c_seq = if row_major {
                Mat::zeros_row_major(m, n)
            } else {
                Mat::zeros(m, n)
            };
            let mut c_auto = c_seq.clone();
            let mut c_t4 = c_seq.clone();

            gemm_avx2(
                0.0,
                c_seq.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            gemm_avx2(
                0.0,
                c_auto.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Auto,
                &mut ws,
            )
            .unwrap();
            gemm_avx2(
                0.0,
                c_t4.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            for i in 0..m {
                for j in 0..n {
                    assert_eq!(c_seq[(i, j)].to_bits(), c_auto[(i, j)].to_bits());
                    assert_eq!(c_seq[(i, j)].to_bits(), c_t4[(i, j)].to_bits());
                }
            }
        }

        let mut s_seq = Mat::zeros(m, m);
        let mut s_t4 = Mat::zeros(m, m);
        syrk_avx2(0.0, s_seq.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws).unwrap();
        syrk_avx2(
            0.0,
            s_t4.as_mut(),
            1.0,
            a.as_ref(),
            Par::Threads(4),
            &mut ws,
        )
        .unwrap();
        assert_bitwise_symmetric(s_t4.as_ref());
        for i in 0..m {
            for j in 0..m {
                assert_eq!(s_seq[(i, j)].to_bits(), s_t4[(i, j)].to_bits());
            }
        }

        let mut gw_seq = Mat::zeros(k, k);
        let mut gw_t4 = Mat::zeros(k, k);
        gram_xtwx_avx2(gw_seq.as_mut(), a.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        gram_xtwx_avx2(gw_t4.as_mut(), a.as_ref(), &w, Par::Threads(4), &mut ws).unwrap();
        assert_bitwise_symmetric(gw_t4.as_ref());
        for i in 0..k {
            for j in 0..k {
                assert_eq!(gw_seq[(i, j)].to_bits(), gw_t4[(i, j)].to_bits());
            }
        }
    }
}
