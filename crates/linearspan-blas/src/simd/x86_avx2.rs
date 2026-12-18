//! Quarantined `x86_64` AVX2+FMA BLIS register-tiled `8 x 6` Level-3 microkernels (`gemm`,
//! `syrk`, lower-only `syrk_lower` / `syr2k_lower`, fused `O(1)`-workspace `gram_xtwx`) and
//! zero-pack direct `8 x 4` / `4 x 4` small-matrix kernels (`<= 32 x 32`).
//!
//! # Register Allocation (`MR = 8, NR = 6`, 16/16 YMM Registers)
//!
//! - `c00..c05`, `c10..c15`: `12` YMM accumulators (`2` vectors of `4 x f64` per column across `6`
//!   columns = `48` `f64` outputs held simultaneously in registers).
//! - `a0`, `a1`: `2` YMM registers streaming `8` contiguous `f64` rows from the packed `A`
//!   micro-panel.
//! - `b_even`, `b_odd`: `2` ping-pong YMM registers broadcasting scalar entries from the `B`
//!   micro-panel overlapped with `vfmadd231pd`.
//! - Total live vector state in the `K`-loop: `12 + 2 + 2 = 16` YMM registers (`0` stack spills).

#![allow(
    unsafe_code,
    reason = "Quarantined x86_64 AVX2+FMA register-tiled BLIS and direct small-matrix Level-3 microkernels audited against scalar mul_add oracles and Miri AVX2 strict provenance."
)]

#[cfg(not(miri))]
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
use std::arch::x86_64::{
    __m128d, __m256d, _mm_fmadd_pd, _mm_loadu_pd, _mm_mul_pd, _mm_set1_pd, _mm_setzero_pd,
    _mm_storeu_pd, _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm256_fmadd_pd,
    _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_setzero_pd,
    _mm256_storeu_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

#[cfg(feature = "rayon")]
use super::packing::{resolve_blis_par_slabs, run_blis_par_slabs};
use super::packing::{
    DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX, KC, MC, MICRO_KC, MR, NC, NR,
    blis_single_slab_scratch_elems, is_small_gemm, is_small_symmetric, mirror_lower_to_upper,
    pack_a_micro_8, pack_a_panel, pack_b_micro_6, pack_b_panel, pack_b_weighted_micro_6,
    pack_b_weighted_panel, packed_a_elems, packed_b_elems, scale_or_zero_mat,
};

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

/// Software L1d prefetch of a live `f64` reference (`no-op` under Miri).
#[cfg(not(miri))]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn prefetch_t0(elem: &f64) {
    let ptr = std::ptr::from_ref(elem).cast::<i8>();
    // SAFETY: `elem` is a live shared reference, `_mm_prefetch` is a non-faulting cache hint,
    // and SSE/AVX2 are enabled by `#[target_feature]`.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(ptr) };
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
    #[inline(always)]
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
/// unrolled 4x along `K` with L1d prefetching on `next_pa` and zero ABI stack spills.
#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn accumulate_8x6_packed(acc: Acc8x6, pa: &[f64], pb: &[f64], next_pa: Option<&[f64]>) -> Acc8x6 {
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

    #[cfg(miri)]
    let _ = next_pa;

    for (q_idx, (aq, bq)) in a_quads.iter().zip(b_quads.iter()).enumerate() {
        #[cfg(not(miri))]
        if let Some(npa) = next_pa {
            let pf_off = q_idx * 32;
            if let Some(elem) = npa.get(pf_off) {
                prefetch_t0(elem);
            }
            if let Some(elem2) = npa.get(pf_off + 16) {
                prefetch_t0(elem2);
            }
        }
        #[cfg(miri)]
        let _ = q_idx;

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

/// Vectorized column-major writeback of `8` contiguous rows `(top, bot)` into `col_slice`.
#[inline(always)]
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

/// Vectorized column-major writeback of `4` contiguous rows into `col_slice[..4]`.
#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn commit_col4_avx2(
    col_slice: &mut [f64],
    vals: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
) {
    let (chunks, _) = col_slice[..4].as_chunks_mut::<4>();
    if beta == 0.0 {
        storeu_pd4(&mut chunks[0], _mm256_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd4(&chunks[0]);
        storeu_pd4(&mut chunks[0], _mm256_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd4(&chunks[0]);
        storeu_pd4(
            &mut chunks[0],
            _mm256_fmadd_pd(alpha_v, vals, _mm256_mul_pd(beta_v, old)),
        );
    }
}

/// Vectorized column-major writeback of `2` contiguous rows into `col_slice[..2]`.
#[inline(always)]
#[target_feature(enable = "avx2,fma")]
fn commit_col2_avx2(
    col_slice: &mut [f64],
    vals: __m128d,
    alpha_v: __m128d,
    beta_v: __m128d,
    beta: f64,
) {
    let (chunks, _) = col_slice[..2].as_chunks_mut::<2>();
    if beta == 0.0 {
        storeu_pd2(&mut chunks[0], _mm_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd2(&chunks[0]);
        storeu_pd2(&mut chunks[0], _mm_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd2(&chunks[0]);
        storeu_pd2(
            &mut chunks[0],
            _mm_fmadd_pd(alpha_v, vals, _mm_mul_pd(beta_v, old)),
        );
    }
}

/// Scalar single-element FMA commit matching `blas3::gemm::commit_entry` bit-for-bit.
#[inline(always)]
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

/// Zero-pack direct `m x 4` column-major AVX2+FMA strip (`8x4` + `4x4` + `2x4` + `1x4`) loading
/// strictly active lanes (`0` stack zeroing, `0` padded-lane `0 * Inf` bleed).
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-tiled direct 4-column kernel keeps slice/stride state in registers."
)]
fn direct_col_strip4_avx2_fma(
    cols: [&mut [f64]; 4],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b_data: &[f64],
    ldb: usize,
    b_col_major: bool,
    j_base: usize,
    k: usize,
) {
    let [c0, c1, c2, c3] = cols;
    let m = c0.len();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);

    let load_b4 = |p: usize| -> [f64; 4] {
        if b_col_major {
            [
                b_data[j_base * ldb + p],
                b_data[(j_base + 1) * ldb + p],
                b_data[(j_base + 2) * ldb + p],
                b_data[(j_base + 3) * ldb + p],
            ]
        } else {
            let off = p * ldb + j_base;
            [
                b_data[off],
                b_data[off + 1],
                b_data[off + 2],
                b_data[off + 3],
            ]
        }
    };

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let z = _mm256_setzero_pd();
        let (mut acc00, mut acc10) = (z, z);
        let (mut acc01, mut acc11) = (z, z);
        let (mut acc02, mut acc12) = (z, z);
        let (mut acc03, mut acc13) = (z, z);

        let mut p = 0_usize;
        while p + 2 <= k {
            let a_off0 = p * lda + ir;
            let (ac0, _) = a_data[a_off0..a_off0 + 8].as_chunks::<4>();
            let a00 = loadu_pd4(&ac0[0]);
            let a10 = loadu_pd4(&ac0[1]);
            let [b00, b01, b02, b03] = load_b4(p);
            let bv0 = _mm256_set1_pd(b00);
            let bv1 = _mm256_set1_pd(b01);
            let bv2 = _mm256_set1_pd(b02);
            let bv3 = _mm256_set1_pd(b03);
            acc00 = _mm256_fmadd_pd(a00, bv0, acc00);
            acc10 = _mm256_fmadd_pd(a10, bv0, acc10);
            acc01 = _mm256_fmadd_pd(a00, bv1, acc01);
            acc11 = _mm256_fmadd_pd(a10, bv1, acc11);
            acc02 = _mm256_fmadd_pd(a00, bv2, acc02);
            acc12 = _mm256_fmadd_pd(a10, bv2, acc12);
            acc03 = _mm256_fmadd_pd(a00, bv3, acc03);
            acc13 = _mm256_fmadd_pd(a10, bv3, acc13);

            let a_off1 = (p + 1) * lda + ir;
            let (ac1, _) = a_data[a_off1..a_off1 + 8].as_chunks::<4>();
            let a01 = loadu_pd4(&ac1[0]);
            let a11 = loadu_pd4(&ac1[1]);
            let [b10, b11, b12, b13] = load_b4(p + 1);
            let bv0_n = _mm256_set1_pd(b10);
            let bv1_n = _mm256_set1_pd(b11);
            let bv2_n = _mm256_set1_pd(b12);
            let bv3_n = _mm256_set1_pd(b13);
            acc00 = _mm256_fmadd_pd(a01, bv0_n, acc00);
            acc10 = _mm256_fmadd_pd(a11, bv0_n, acc10);
            acc01 = _mm256_fmadd_pd(a01, bv1_n, acc01);
            acc11 = _mm256_fmadd_pd(a11, bv1_n, acc11);
            acc02 = _mm256_fmadd_pd(a01, bv2_n, acc02);
            acc12 = _mm256_fmadd_pd(a11, bv2_n, acc12);
            acc03 = _mm256_fmadd_pd(a01, bv3_n, acc03);
            acc13 = _mm256_fmadd_pd(a11, bv3_n, acc13);
            p += 2;
        }
        if p < k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let a1 = loadu_pd4(&ac[1]);
            let [b0, b1, b2, b3] = load_b4(p);
            let bv0 = _mm256_set1_pd(b0);
            let bv1 = _mm256_set1_pd(b1);
            let bv2 = _mm256_set1_pd(b2);
            let bv3 = _mm256_set1_pd(b3);
            acc00 = _mm256_fmadd_pd(a0, bv0, acc00);
            acc10 = _mm256_fmadd_pd(a1, bv0, acc10);
            acc01 = _mm256_fmadd_pd(a0, bv1, acc01);
            acc11 = _mm256_fmadd_pd(a1, bv1, acc11);
            acc02 = _mm256_fmadd_pd(a0, bv2, acc02);
            acc12 = _mm256_fmadd_pd(a1, bv2, acc12);
            acc03 = _mm256_fmadd_pd(a0, bv3, acc03);
            acc13 = _mm256_fmadd_pd(a1, bv3, acc13);
        }

        commit_col8_avx2(&mut c0[ir..ir + 8], acc00, acc10, alpha_v4, beta_v4, beta, true);
        commit_col8_avx2(&mut c1[ir..ir + 8], acc01, acc11, alpha_v4, beta_v4, beta, true);
        commit_col8_avx2(&mut c2[ir..ir + 8], acc02, acc12, alpha_v4, beta_v4, beta, true);
        commit_col8_avx2(&mut c3[ir..ir + 8], acc03, acc13, alpha_v4, beta_v4, beta, true);
        ir += 8;
    }

    if ir + 4 <= m {
        let z = _mm256_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let [b0, b1, b2, b3] = load_b4(p);
            acc0 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b0), acc0);
            acc1 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b1), acc1);
            acc2 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b2), acc2);
            acc3 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b3), acc3);
        }
        commit_col4_avx2(&mut c0[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c1[ir..ir + 4], acc1, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c2[ir..ir + 4], acc2, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c3[ir..ir + 4], acc3, alpha_v4, beta_v4, beta);
        ir += 4;
    }

    if ir + 2 <= m {
        let z = _mm_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            let a0 = loadu_pd2(&ac[0]);
            let [b0, b1, b2, b3] = load_b4(p);
            acc0 = _mm_fmadd_pd(a0, _mm_set1_pd(b0), acc0);
            acc1 = _mm_fmadd_pd(a0, _mm_set1_pd(b1), acc1);
            acc2 = _mm_fmadd_pd(a0, _mm_set1_pd(b2), acc2);
            acc3 = _mm_fmadd_pd(a0, _mm_set1_pd(b3), acc3);
        }
        commit_col2_avx2(&mut c0[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c1[ir..ir + 2], acc1, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c2[ir..ir + 2], acc2, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c3[ir..ir + 2], acc3, alpha_v2, beta_v2, beta);
        ir += 2;
    }

    if ir < m {
        let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for p in 0..k {
            let av = a_data[p * lda + ir];
            let [b0, b1, b2, b3] = load_b4(p);
            s0 = av.mul_add(b0, s0);
            s1 = av.mul_add(b1, s1);
            s2 = av.mul_add(b2, s2);
            s3 = av.mul_add(b3, s3);
        }
        commit_scalar_entry(&mut c0[ir], s0, alpha, beta, true);
        commit_scalar_entry(&mut c1[ir], s1, alpha, beta, true);
        commit_scalar_entry(&mut c2[ir], s2, alpha, beta, true);
        commit_scalar_entry(&mut c3[ir], s3, alpha, beta, true);
    }
}

/// Zero-pack direct `m x 1` column-major AVX2+FMA strip for `1..3` trailing columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal register-tiled direct 1-column kernel keeps slice/stride state in registers."
)]
fn direct_col_strip1_avx2_fma(
    col: &mut [f64],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b_data: &[f64],
    ldb: usize,
    b_col_major: bool,
    j_col: usize,
    k: usize,
) {
    let m = col.len();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);

    let load_b1 = |p: usize| -> f64 {
        if b_col_major {
            b_data[j_col * ldb + p]
        } else {
            b_data[p * ldb + j_col]
        }
    };

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let bv = _mm256_set1_pd(load_b1(p));
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), bv, acc0);
            acc1 = _mm256_fmadd_pd(loadu_pd4(&ac[1]), bv, acc1);
        }
        commit_col8_avx2(&mut col[ir..ir + 8], acc0, acc1, alpha_v4, beta_v4, beta, true);
        ir += 8;
    }
    if ir + 4 <= m {
        let mut acc0 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), _mm256_set1_pd(load_b1(p)), acc0);
        }
        commit_col4_avx2(&mut col[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        ir += 4;
    }
    if ir + 2 <= m {
        let mut acc0 = _mm_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            acc0 = _mm_fmadd_pd(loadu_pd2(&ac[0]), _mm_set1_pd(load_b1(p)), acc0);
        }
        commit_col2_avx2(&mut col[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        ir += 2;
    }
    if ir < m {
        let mut s0 = 0.0_f64;
        for p in 0..k {
            s0 = a_data[p * lda + ir].mul_add(load_b1(p), s0);
        }
        commit_scalar_entry(&mut col[ir], s0, alpha, beta, true);
    }
}

/// Attempt zero-pack direct register-tiled AVX2+FMA GEMM on small column-major `C` when `A` has
/// unit-strided columns and `B` has unit-strided columns or rows (`0` stack packing buffers).
#[target_feature(enable = "avx2,fma")]
fn try_gemm_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let m = c.nrows();
    let n = c.ncols();
    let k = a.ncols();
    if !c.is_col_major() || (m > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };
    let (b_data, ldb, b_col_major) = if let Some((bd, ld)) = b.try_strided_col_major() {
        (bd, ld, true)
    } else if let Some((bd, ld)) = b.try_strided_row_major() {
        (bd, ld, false)
    } else {
        return false;
    };

    let mut jr = 0_usize;
    while jr + 4 <= n {
        let Some(cols4) = c.col_slices_4_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip4_avx2_fma(
            cols4,
            alpha,
            beta,
            a_data,
            lda,
            b_data,
            ldb,
            b_col_major,
            jr,
            k,
        );
        jr += 4;
    }
    while jr < n {
        let Some(col1) = c.col_slice_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip1_avx2_fma(
            col1,
            alpha,
            beta,
            a_data,
            lda,
            b_data,
            ldb,
            b_col_major,
            jr,
            k,
        );
        jr += 1;
    }
    true
}

/// Attempt zero-pack direct register-tiled AVX2+FMA lower-triangle SYRK ($C \leftarrow \beta C + \alpha A A^\top$,
/// writing strictly `i >= j`) on small `n <= 32, k <= 64` matrices without stack packing.
#[target_feature(enable = "avx2,fma")]
fn try_syrk_lower_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
) -> bool {
    let n = c.nrows();
    let k = a.ncols();
    if !c.is_col_major() || (n > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };

    let mut jr = 0_usize;
    while jr + 4 <= n {
        // 1. Diagonal 4x4 lower-triangular block `jr..jr+4, jr..jr+4` in 4 YMM accumulators.
        let z = _mm256_setzero_pd();
        let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
        for p in 0..k {
            let off = p * lda + jr;
            let (ac, _) = a_data[off..off + 4].as_chunks::<4>();
            let av = loadu_pd4(&ac[0]);
            d0 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][0]), d0);
            d1 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][1]), d1);
            d2 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][2]), d2);
            d3 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][3]), d3);
        }
        let mut diag_cols = [[0.0_f64; 4]; 4];
        storeu_pd4(&mut diag_cols[0], d0);
        storeu_pd4(&mut diag_cols[1], d1);
        storeu_pd4(&mut diag_cols[2], d2);
        storeu_pd4(&mut diag_cols[3], d3);

        let Some(cols_diag) = c.col_slices_4_mut(jr, jr, 4) else {
            return false;
        };
        for (dj, col_dst) in cols_diag.into_iter().enumerate() {
            for di in dj..4 {
                commit_scalar_entry(&mut col_dst[di], diag_cols[dj][di], alpha, beta, true);
            }
        }

        // 2. Strictly-below-diagonal `(n - jr - 4) x 4` block via direct 4-column AVX2 GEMM!
        let rem = n - (jr + 4);
        if rem > 0 {
            let Some(cols_sub) = c.col_slices_4_mut(jr + 4, jr, rem) else {
                return false;
            };
            direct_col_strip4_avx2_fma(
                cols_sub,
                alpha,
                beta,
                &a_data[jr + 4..],
                lda,
                a_data,
                lda,
                false,
                jr,
                k,
            );
        }
        jr += 4;
    }

    while jr < n {
        let rem_inc = n - jr;
        let Some(col_dst) = c.col_slice_mut(jr, jr, rem_inc) else {
            return false;
        };
        direct_col_strip1_avx2_fma(
            col_dst,
            alpha,
            beta,
            &a_data[jr..],
            lda,
            a_data,
            lda,
            false,
            jr,
            k,
        );
        jr += 1;
    }
    true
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

/// Commit a `(mr_tile x nr_tile)` (`<= 8 x 6`) accumulator tile into `c[i_base.., j_base..]`
/// with zero `submatrix_mut` overhead on both packed and strided column-major / row-major views.
#[inline(always)]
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
    if mr_tile == MR {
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

        // Unified Fast Path 1: Packed OR strided column-major C (`0` submatrix_mut calls!).
        if nr_tile == NR {
            if let Some(cols6) = c.col_slices_6_mut(i_base, j_base, MR) {
                for (col_s, &(top, bot)) in cols6.into_iter().zip(cols_ymm.iter()) {
                    commit_col8_avx2(col_s, top, bot, alpha_v4, beta_v4, beta, first_k);
                }
                return;
            }
            // Unified Fast Path 2: Packed OR strided row-major C via 8-row slice borrow.
            if let Some(rows8) = c.row_slices_8_mut(i_base, j_base, NR) {
                let alpha_v2 = _mm_set1_pd(alpha);
                let beta_v2 = _mm_set1_pd(beta);
                let top_rows =
                    transpose_4x6_half(acc.c00, acc.c01, acc.c02, acc.c03, acc.c04, acc.c05);
                let bot_rows =
                    transpose_4x6_half(acc.c10, acc.c11, acc.c12, acc.c13, acc.c14, acc.c15);
                for (row_s, &(l4, r2)) in
                    rows8.into_iter().zip(top_rows.iter().chain(bot_rows.iter()))
                {
                    commit_row6_avx2(
                        row_s, l4, r2, alpha_v4, beta_v4, alpha_v2, beta_v2, beta, first_k,
                    );
                }
                return;
            }
        } else if c.is_col_major() && c.row_stride() == 1 {
            // Vectorize full-height right-edge column remainders (`nr_tile` in `1..=5`).
            let mut all_ok = true;
            for (dj, &(top, bot)) in cols_ymm.iter().enumerate().take(nr_tile) {
                if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, MR) {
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
    }

    // Bottom-edge row remainder (`mr_tile < 8`) or arbitrary non-unit-strided fallback.
    let cols = acc.to_cols();
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
            if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, mr_tile) {
                for (slot, &val) in col_s.iter_mut().zip(col_vals.iter()) {
                    commit_scalar_entry(slot, val, alpha, beta, first_k);
                }
            } else {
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
        return;
    }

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
/// tile into `c[i_base.., j_base..]`. Strictly-below-diagonal tiles delegate directly to
/// [`commit_tile_rect_8x6`] for full vectorized writeback.
#[inline(always)]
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
    if c.is_col_major() && (c.row_stride() == 1 || mr_tile == 1) {
        for (dj, col_vals) in cols.iter().enumerate().take(nr_tile) {
            let gj = gj0 + dj;
            if let Some(col_s) = c.col_slice_mut(i_base, j_base + dj, mr_tile) {
                for (di, (slot, &val)) in col_s.iter_mut().zip(col_vals.iter()).enumerate() {
                    if gi0 + di >= gj {
                        commit_scalar_entry(slot, val, alpha, beta, first_k);
                    }
                }
                continue;
            }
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
        return;
    }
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

    if k <= DIRECT_SMALL_K_MAX
        && let (Ok(a_sub), Ok(b_sub)) = (a.subrows(row_off, m), b.subcols(col_off, n))
        && try_gemm_direct_small_avx2_fma(beta, &mut c_slab, alpha, a_sub, b_sub)
    {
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
                        None,
                    );
                    sub_p += sub_kc;
                }

                commit_tile_rect_8x6(
                    &mut c_slab,
                    ir,
                    jr,
                    mr_tile,
                    nr_tile,
                    tile_acc,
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
                let pa_used = packed_a_elems(mc, kc);
                let pack_a_mc = &mut pack_a[..pa_used];
                pack_a_panel(a, row_off + i0, mc, p0, kc, pack_a_mc);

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
                        let pa = &pack_a_mc[a_strip..a_strip + a_step];
                        let next_pa = pack_a_mc.get(a_strip + a_step..a_strip + 2 * a_step);
                        let acc = accumulate_8x6_packed(Acc8x6::zero(), pa, pb, next_pa);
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
                            None,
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
/// `syrk`, `syrk_lower`, `syr2k_lower`, and fused `gram_xtwx` (~2x fewer FLOPs by skipping all
/// strict upper-triangle blocks and micro-tiles).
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
                let pa_used = packed_a_elems(mc, kc);
                let pack_a_mc = &mut pack_a[..pa_used];
                pack_a_fn(row_off + i0, mc, p0, kc, pack_a_mc);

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
                            let pa = &pack_a_mc[a_strip..a_strip + a_step];
                            let next_pa = pack_a_mc.get(a_strip + a_step..a_strip + 2 * a_step);
                            let acc = accumulate_8x6_packed(Acc8x6::zero(), pa, pb, next_pa);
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
    mut c: MatMut<'_, f64>,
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

    if m <= DIRECT_SMALL_DIM_MAX && n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        let handled = unsafe { try_gemm_direct_small_avx2_fma(beta, &mut c, alpha, a, b) };
        if handled {
            return Ok(());
        }
    }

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
        let num_slabs = resolve_blis_par_slabs(m, n, k, false, par, split_dim);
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
    mut c: MatMut<'_, f64>,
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

    // Zero-pack direct small-matrix path (`<= 32x32, k <= 64`, 0 Workspace traffic even cold!).
    if m <= DIRECT_SMALL_DIM_MAX && n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        let handled = unsafe { try_gemm_direct_small_avx2_fma(beta, &mut c, alpha, a, b) };
        if handled {
            return Ok(());
        }
    }

    // Bypass Workspace completely on the small-matrix sequential path.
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
            if resolve_blis_par_slabs(m, n, k, false, par, split_dim) > 1 {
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

/// Shared parallel/sequential driver running a packed BLIS lower-triangle AVX2+FMA kernel,
/// optionally mirroring the lower triangle onto the strict upper triangle.
fn run_symmetric_lower_packed(
    mut out: MatMut<'_, f64>,
    k: usize,
    mirror_upper: bool,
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
        let num_slabs = resolve_blis_par_slabs(n, n, k, true, par, split_dim);
        if num_slabs > 1 {
            let per_slab = blis_single_slab_scratch_elems(n, n, k);
            let bytes = Workspace::bytes_for::<f64>(per_slab * num_slabs)?;
            let frame = ws.try_scope(bytes)?;
            run_blis_par_slabs(out.reborrow_mut(), par, num_slabs, per_slab, frame, slab_fn)?;
            if mirror_upper {
                mirror_lower_to_upper(&mut out);
            }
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
    if mirror_upper {
        mirror_lower_to_upper(&mut out);
    }
    Ok(())
}

/// Scale or zero the lower triangle (`i >= j`) of `c` when `k == 0 || alpha == 0.0`, optionally
/// mirroring to the strict upper triangle.
fn scale_or_zero_symmetric(mut c: MatMut<'_, f64>, beta: f64, mirror_upper: bool) {
    let n = c.nrows();
    if beta == 0.0 {
        if mirror_upper {
            c.fill(0.0);
        } else {
            for j in 0..n {
                if let Some(col_s) = c.col_slice_mut(j, j, n - j) {
                    col_s.fill(0.0);
                } else {
                    for i in j..n {
                        c[(i, j)] = 0.0;
                    }
                }
            }
        }
    } else if mirror_upper {
        for j in 0..n {
            c[(j, j)] *= beta;
            for i in (j + 1)..n {
                let v = c[(i, j)] * beta;
                c[(i, j)] = v;
                c[(j, i)] = v;
            }
        }
    } else if beta != 1.0 {
        for j in 0..n {
            if let Some(col_s) = c.col_slice_mut(j, j, n - j) {
                for v in col_s {
                    *v *= beta;
                }
            } else {
                for i in j..n {
                    c[(i, j)] *= beta;
                }
            }
        }
    }
}

/// Shared AVX2+FMA SYRK implementation with configurable `mirror_upper` (`true` for `syrk_into`,
/// `false` for `syrk_lower_into` used in Cholesky Schur complement updates).
pub(crate) fn syrk_avx2_impl(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    mirror_upper: bool,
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
        scale_or_zero_symmetric(c, beta, mirror_upper);
        return Ok(());
    }

    if n <= DIRECT_SMALL_DIM_MAX && k <= DIRECT_SMALL_K_MAX {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        let handled = unsafe { try_syrk_lower_direct_small_avx2_fma(beta, &mut c, alpha, a) };
        if handled {
            if mirror_upper {
                mirror_lower_to_upper(&mut c);
            }
            return Ok(());
        }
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
        if mirror_upper {
            mirror_lower_to_upper(&mut c);
        }
        return Ok(());
    }

    let a_t = a.transpose();
    run_symmetric_lower_packed(
        c,
        k,
        mirror_upper,
        par,
        ws,
        |c_part, r_off, c_off, scratch| {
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
        },
    )
}

/// Dispatch entry for `syrk_dispatch` ($C \leftarrow \beta C + \alpha A A^\top$, bitwise symmetric).
#[inline]
pub(crate) fn syrk_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    syrk_avx2_impl(beta, c, alpha, a, true, par, ws)
}

/// Dispatch entry for `syrk_lower_dispatch` ($C_{ij} \leftarrow \beta C_{ij} + \alpha (A A^\top)_{ij}$
/// for $i \ge j$ only, leaving $i < j$ untouched).
#[inline]
pub(crate) fn syrk_lower_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    syrk_avx2_impl(beta, c, alpha, a, false, par, ws)
}

/// Dispatch entry for `syr2k_lower_dispatch` ($C_{ij} \leftarrow \beta C_{ij} + \alpha (A B^\top + B A^\top)_{ij}$
/// for $i \ge j$ only, leaving $i < j$ untouched, ~2x fewer FLOPs than two full GEMMs).
pub(crate) fn syr2k_lower_avx2(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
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
        scale_or_zero_symmetric(c, beta, false);
        return Ok(());
    }

    let a_t = a.transpose();
    let b_t = b.transpose();
    run_symmetric_lower_packed(c, k, false, par, ws, |mut c_part, r_off, c_off, scratch| {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                beta,
                c_part.reborrow_mut(),
                alpha,
                k,
                r_off,
                c_off,
                scratch,
                |r0, mc, p0, kc, dst| pack_a_panel(a, r0, mc, p0, kc, dst),
                |c0, nc, p0, kc, dst| pack_b_panel(b_t, p0, kc, c0, nc, dst),
            );
        }
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at entry.
        unsafe {
            symmetric_lower_slab_packed_avx2_fma(
                1.0,
                c_part,
                alpha,
                k,
                r_off,
                c_off,
                scratch,
                |r0, mc, p0, kc, dst| pack_a_panel(b, r0, mc, p0, kc, dst),
                |c0, nc, p0, kc, dst| pack_b_panel(a_t, p0, kc, c0, nc, dst),
            );
        }
    })
}

/// Dispatch entry for `gram_xtwx_dispatch` ($\text{out} \leftarrow X^\top \operatorname{diag}(w) X$,
/// fused weighted packing, `O(1)` workspace in `n`, signed weights, bitwise symmetric).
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

    run_symmetric_lower_packed(out, n, true, par, ws, |o_part, r_off, c_off, scratch| {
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
        gemm_avx2, gemm_slab_packed_avx2_fma, gemm_slab_small_avx2_fma, gram_xtwx_avx2,
        has_avx2_fma, syr2k_lower_avx2, syrk_avx2, syrk_lower_avx2,
    };
    use crate::blas3::{
        gemm_scalar_into, gram_xtwx_scalar_into, syr2k_lower_scalar_into, syrk_lower_scalar_into,
        syrk_scalar_into,
    };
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
    fn gemm_avx2_matches_scalar_oracle_across_0_to_67_remainders_and_direct_equals_packed_0_ulp() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();

        #[cfg(not(miri))]
        let dims: Vec<(usize, usize, usize)> = {
            let mut v = Vec::new();
            for m in 0..=67 {
                let n = (m * 5 + 3) % 68;
                let k = (m * 7 + 11) % 68;
                v.push((m, n, k));
            }
            for m in 1..=17 {
                for n in 1..=13 {
                    v.push((m, n, 19));
                }
            }
            v.push((8, 8, 8));
            v.push((16, 16, 16));
            v.push((32, 32, 32));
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
            (8, 8, 8),
            (9, 7, 17),
            (15, 11, 13),
            (16, 16, 16),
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

        // Verify parity between small-matrix direct path and packed BLIS path!
        for &(m, n, k) in &[(8, 6, 15), (8, 8, 8), (13, 11, 19), (16, 12, 17)] {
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
                                "direct vs packed 0-ULP mismatch at ({i},{j}) for ({m},{n},{k})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gemm_syrk_syrk_lower_syr2k_lower_and_gram_xtwx_cover_layouts_strides_and_ieee() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();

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

        let syrk_dims: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 4), (7, 5), (15, 19), (27, 21)]
        } else {
            &[(0, 4), (7, 5), (16, 13), (32, 25), (67, 53), (149, 133)]
        };
        for &(dim, depth) in syrk_dims {
            let x = Mat::from_fn(depth, dim, |i, j| {
                (((i * 9 + j * 5) % 23) as f64 - 11.0) * 0.08
            });
            let y = Mat::from_fn(dim, depth, |i, j| {
                (((i * 3 + j * 11) % 19) as f64 - 9.0) * 0.06
            });
            let x_rm = x.to_row_major();
            let weights: Vec<f64> = (0..depth).map(|t| ((t % 11) as f64 - 5.0) * 0.35).collect();

            let mut s_got_cm = Mat::from_fn(dim, dim, |i, j| (i.min(j) + 1) as f64 * 0.25);
            let mut s_got_rm = s_got_cm.to_row_major();
            let mut s_ref_m = s_got_cm.clone();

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
                s_ref_m.as_mut(),
                1.25,
                x.as_ref().transpose(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            assert_bitwise_symmetric(s_got_cm.as_ref());
            assert_bitwise_symmetric(s_got_rm.as_ref());
            assert_oracle_parity(s_got_cm.as_ref(), s_ref_m.as_ref(), depth, "syrk cm");
            assert_oracle_parity(s_got_rm.as_ref(), s_ref_m.as_ref(), depth, "syrk rm");

            // Verify `syrk_lower_avx2` and `syr2k_lower_avx2` preserve NaN sentinel in strict upper triangle!
            let mut sl_got = Mat::from_fn(dim, dim, |i, j| if i < j { f64::NAN } else { 0.5 });
            let mut sl_ref = sl_got.clone();
            syrk_lower_avx2(
                0.75,
                sl_got.as_mut(),
                -1.25,
                y.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syrk_lower_scalar_into(
                0.75,
                sl_ref.as_mut(),
                -1.25,
                y.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_oracle_parity(sl_got.as_ref(), sl_ref.as_ref(), depth, "syrk_lower");

            let mut s2_got = Mat::from_fn(dim, dim, |i, j| if i < j { f64::NAN } else { 0.25 });
            let mut s2_ref = s2_got.clone();
            syr2k_lower_avx2(
                1.0,
                s2_got.as_mut(),
                -1.0,
                x.as_ref().transpose(),
                y.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            syr2k_lower_scalar_into(
                1.0,
                s2_ref.as_mut(),
                -1.0,
                x.as_ref().transpose(),
                y.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            assert_oracle_parity(s2_got.as_ref(), s2_ref.as_ref(), 2 * depth, "syr2k_lower");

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
