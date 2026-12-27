//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`) direct and
//! single-side-packed Level-3 kernels:
//!
//! - **Target 1A (`tall_l1_b_avx512`):** Zero-workspace tall `ColMajor` `A` (`m >= 64`) ×
//!   L1d-stack-packed `B` (`<= 16 KiB`), covering tall/Woodbury GEMM with zero `A` packing.
//! - **Target 1B (`medium_*_avx512`):** Zero-workspace all-8-layout-triple direct/stack-tiled
//!   `16 x W` ZMM GEMM (`N = 31..96`, narrow panels) with Miri-clean `(8 + 4 + 2 + 1)` tails.
//! - **4T Fused Checked GEMM (`try_fused_checked_par_avx512`):** Two-phase `Par::with_batch`
//!   parallel `p0 = 0` pack+check with zero-mutation rollback and `1T == 4T` `0`-ULP parity.
//! - **ZMM TRSM / TRMM Leaves:** `16`-col ZMM diagonal TRSM (`trsm_{lower,upper}_diag_avx512`),
//!   zero-staging left-TRSM `ColMajor` update (`try_trsm_left_update_avx512`), right-TRSM
//!   `16 + 8 + 4` panel (`trsm_panel_avx512`), and `16 x 8` ZMM left / right-transposed TRMM.
//!
//! Strictly Miri AVX-512 clean: uses ONLY fixed-width `(8 + 4 + 2 + 1)` unaligned loads/stores
//! and `_mm256_testz_si256` flag reduction (zero `_mm512_permutexvar_pd`, `_mm512_cmp*_mask`,
//! `_mm512_cvtps_pd`, or `_mm512_mask*_loadu/storeu_pd`).

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512 direct GEMM, TRSM, and TRMM microkernels with strict-provenance-safe fixed-width loads/stores."
)]

use std::arch::x86_64::{
    __m128d, __m256d, __m512d, __m512i, _mm_fmadd_pd, _mm_loadu_pd, _mm_mul_pd, _mm_set1_pd,
    _mm_setzero_pd, _mm_storeu_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd,
    _mm256_or_si256, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
    _mm256_testz_si256, _mm512_add_epi64, _mm512_castpd_si512, _mm512_castsi512_si256,
    _mm512_div_pd, _mm512_extracti64x4_epi64, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mul_pd,
    _mm512_or_si512, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setzero_pd, _mm512_setzero_si512,
    _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace};

use super::packing::{KC, packed_panel_elems, round_up_tile};
use super::packing_par::{
    L1D_PHASE_PAD_F64, TRI_NONE, effective_panel_caps_512, seq_scratch_elems_512,
    with_col_slices_8_mut,
};
#[cfg(feature = "rayon")]
use super::packing_par::{
    par_shared_col_layout_512, resolve_avx512_workers, run_shared_par_checked_16x8,
};
#[cfg(feature = "rayon")]
use super::x86_avx512::{GemmArgs, compute_shared_task_avx512};
use super::x86_avx512::{
    cache_blocking_avx512, compute_panel_16x8, cpuid_has_heavy_avx512_license, has_avx512,
    pack_a_panel_avx512, pack_b_panel_avx512,
};
use crate::products::ordinary;

const MR_512: usize = 16;
const NR_512: usize = 8;

/// Portable L1d unpackless floor (`2 * MR_512 = 32` in release, `MR_512 = 16` under Miri): when
/// all three GEMM axes lie at or below this floor, `A + B + C` (`<= 24 KiB`) fit simultaneously in
/// 32 KiB L1d across `<= 2` ZMM row tiles, so `x86_avx2_small`'s unpackless in-register kernels
/// avoid `B`-packing and stack zero-fill overhead.
pub(super) const L1D_UNPACKLESS_ZMM_FLOOR: usize = if cfg!(miri) { MR_512 } else { 2 * MR_512 };

#[cfg(not(miri))]
const MEDIUM_SMALL_K: usize = 64;
#[cfg(miri)]
const MEDIUM_SMALL_K: usize = KC;
#[cfg(not(miri))]
const MEDIUM_SMALL_B_ROWS: usize = 64;
#[cfg(miri)]
const MEDIUM_SMALL_B_ROWS: usize = L1D_PACK_B_F64 / NR_512;

/// Portable L1d stack budget for packed `B` (`2048` `f64`s = `16 KiB`, `256` under Miri).
#[cfg(not(miri))]
const L1D_PACK_B_F64: usize = 2048;
#[cfg(miri)]
const L1D_PACK_B_F64: usize = 256;

/// Row block height in `tall_l1_b_avx512` keeping streamed `A` hot in L1d/L2 across `jr`.
#[cfg(not(miri))]
const TALL_ROW_BLOCK: usize = 128;
#[cfg(miri)]
const TALL_ROW_BLOCK: usize = 32;

/// Maximum TRSM/TRMM leaf order handled in stack registers (`32` release, `16` Miri).
#[cfg(not(miri))]
const LEAF_MAX: usize = 32;
#[cfg(miri)]
const LEAF_MAX: usize = 16;

// --- Single-op Miri-clean unaligned loads, stores, transpose, and flag helpers ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd8(src: &[f64; 8]) -> __m512d {
    // SAFETY: `src` is a live shared `[f64; 8]` (64B provenance); unaligned load; `avx512f` active.
    unsafe { _mm512_loadu_pd(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_pd8(dst: &mut [f64; 8], vals: __m512d) {
    // SAFETY: `dst` is an exclusive `[f64; 8]` (64B provenance); unaligned store; `avx512f` active.
    unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), vals) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    // SAFETY: `src` is a live shared `[f64; 4]` (32B provenance); unaligned load; AVX implied.
    unsafe { _mm256_loadu_pd(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    // SAFETY: `dst` is an exclusive `[f64; 4]` (32B provenance); unaligned store; AVX implied.
    unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), vals) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd2(src: &[f64; 2]) -> __m128d {
    // SAFETY: `src` is a live shared `[f64; 2]` (16B provenance); unaligned load; SSE2 implied.
    unsafe { _mm_loadu_pd(src.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_pd2(dst: &mut [f64; 2], vals: __m128d) {
    // SAFETY: `dst` is an exclusive `[f64; 2]` (16B provenance); unaligned store; SSE2 implied.
    unsafe { _mm_storeu_pd(dst.as_mut_ptr(), vals) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
pub(super) fn transpose8x8_from(mut load: impl FnMut(usize) -> __m512d) -> [__m512d; 8] {
    let mut half = |base| {
        let (v0, v1, v2, v3) = (load(base), load(base + 1), load(base + 2), load(base + 3));
        let (t0, t1) = (_mm512_unpacklo_pd(v0, v1), _mm512_unpackhi_pd(v0, v1));
        let (t2, t3) = (_mm512_unpacklo_pd(v2, v3), _mm512_unpackhi_pd(v2, v3));
        (
            _mm512_shuffle_f64x2::<0x44>(t0, t2),
            _mm512_shuffle_f64x2::<0xEE>(t0, t2),
            _mm512_shuffle_f64x2::<0x44>(t1, t3),
            _mm512_shuffle_f64x2::<0xEE>(t1, t3),
        )
    };
    let (u0, u1, u2, u3) = half(0);
    let (u4, u5, u6, u7) = half(4);
    [
        _mm512_shuffle_f64x2::<0x88>(u0, u4),
        _mm512_shuffle_f64x2::<0x88>(u2, u6),
        _mm512_shuffle_f64x2::<0xDD>(u0, u4),
        _mm512_shuffle_f64x2::<0xDD>(u2, u6),
        _mm512_shuffle_f64x2::<0x88>(u1, u5),
        _mm512_shuffle_f64x2::<0x88>(u3, u7),
        _mm512_shuffle_f64x2::<0xDD>(u1, u5),
        _mm512_shuffle_f64x2::<0xDD>(u3, u7),
    ]
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accum_ord_flag(flag: __m512i, v: __m512d, neg767: __m512i) -> __m512i {
    _mm512_or_si512(flag, _mm512_add_epi64(_mm512_castpd_si512(v), neg767))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ord_flag_ok_512(flag: __m512i) -> bool {
    let combined = _mm256_or_si256(
        _mm512_castsi512_si256(flag),
        _mm512_extracti64x4_epi64::<1>(flag),
    );
    _mm256_testz_si256(combined, _mm256_set1_epi64x(0x600_i64 << 52)) != 0
}

/// Miri-clean ZMM ordinary-range slice validator (`0` `_mm512_cmpeq_epi64_mask`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn ordinary_slice_512(s: &[f64]) -> bool {
    let neg767 = _mm512_set1_epi64(-(767_i64 << 52));
    let (mut f0, mut f1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    let (b16, rem16) = s.as_chunks::<16>();
    for blk in b16 {
        let c = blk.as_chunks::<8>().0;
        f0 = accum_ord_flag(f0, loadu_pd8(&c[0]), neg767);
        f1 = accum_ord_flag(f1, loadu_pd8(&c[1]), neg767);
    }
    if let [c0] = rem16.as_chunks::<8>().0 {
        f0 = accum_ord_flag(f0, loadu_pd8(c0), neg767);
    }
    if !rem16.as_chunks::<8>().1.iter().all(|&v| ordinary(v)) {
        return false;
    }
    ord_flag_ok_512(_mm512_or_si512(f0, f1)) || s.iter().all(|&v| ordinary(v))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn is_ordinary_mat_avx512_inner(a: MatRef<'_, f64>) -> bool {
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return ordinary_slice_512(flat);
    }
    if let Some((data, cs)) = a.try_strided_col_major() {
        let m = a.nrows();
        return (0..a.ncols()).all(|j| ordinary_slice_512(&data[j * cs..j * cs + m]));
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        let n = a.ncols();
        return (0..a.nrows()).all(|i| ordinary_slice_512(&data[i * rs..i * rs + n]));
    }
    (0..a.ncols()).all(|j| (0..a.nrows()).all(|i| ordinary(a[(i, j)])))
}

#[cfg(feature = "rayon")]
#[inline]
pub(super) fn is_ordinary_mat_avx512(a: MatRef<'_, f64>) -> bool {
    if !has_avx512() {
        return false;
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA above; `a` is read-only.
    unsafe { is_ordinary_mat_avx512_inner(a) }
}

/// Safe disjoint borrow of `W` (`1..=8`) consecutive column slices of length `len` at `(i0, j0)`.
macro_rules! with_cols_w {
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 8, |$cols:ident| $body:expr) => {
        with_col_slices_8_mut($c, $i0, $j0, $len, |$cols| $body)
    };
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 6, |$cols:ident| $body:expr) => {
        $c.col_slices_6_mut($i0, $j0, $len).map(|$cols| $body)
    };
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 4, |$cols:ident| $body:expr) => {
        $c.col_slices_4_mut($i0, $j0, $len).map(|$cols| $body)
    };
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 1, |$cols:ident| $body:expr) => {
        $c.col_slice_mut($i0, $j0, $len).map(|s0| {
            let $cols = [s0];
            $body
        })
    };
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 7, |$cols:ident| $body:expr) => {{
        if $c.is_col_major()
            && $j0 + 7 <= $c.ncols()
            && let Ok((_, rest)) = $c.reborrow_mut().split_at_col_mut($j0)
            && let Ok((mut l4, rest)) = rest.split_at_col_mut(4)
            && let Ok((mut c4, rest)) = rest.split_at_col_mut(1)
            && let Ok((mut c5, mut c6)) = rest.split_at_col_mut(1)
            && let (Some([s0, s1, s2, s3]), Some(s4), Some(s5), Some(s6)) = (
                l4.col_slices_4_mut($i0, 0, $len),
                c4.col_slice_mut($i0, 0, $len),
                c5.col_slice_mut($i0, 0, $len),
                c6.col_slice_mut($i0, 0, $len),
            )
        {
            let $cols = [s0, s1, s2, s3, s4, s5, s6];
            Some($body)
        } else {
            None
        }
    }};
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 5, |$cols:ident| $body:expr) => {{
        if $c.is_col_major()
            && $j0 + 5 <= $c.ncols()
            && let Ok((_, rest)) = $c.reborrow_mut().split_at_col_mut($j0)
            && let Ok((mut l4, mut c4)) = rest.split_at_col_mut(4)
            && let (Some([s0, s1, s2, s3]), Some(s4)) = (
                l4.col_slices_4_mut($i0, 0, $len),
                c4.col_slice_mut($i0, 0, $len),
            )
        {
            let $cols = [s0, s1, s2, s3, s4];
            Some($body)
        } else {
            None
        }
    }};
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 3, |$cols:ident| $body:expr) => {{
        if $c.is_col_major()
            && $j0 + 3 <= $c.ncols()
            && let Ok((_, rest)) = $c.reborrow_mut().split_at_col_mut($j0)
            && let Ok((mut c0, rest)) = rest.split_at_col_mut(1)
            && let Ok((mut c1, mut c2)) = rest.split_at_col_mut(1)
            && let (Some(s0), Some(s1), Some(s2)) = (
                c0.col_slice_mut($i0, 0, $len),
                c1.col_slice_mut($i0, 0, $len),
                c2.col_slice_mut($i0, 0, $len),
            )
        {
            let $cols = [s0, s1, s2];
            Some($body)
        } else {
            None
        }
    }};
    ($c:expr, $i0:expr, $j0:expr, $len:expr, 2, |$cols:ident| $body:expr) => {{
        if $c.is_col_major()
            && $j0 + 2 <= $c.ncols()
            && let Ok((_, rest)) = $c.reborrow_mut().split_at_col_mut($j0)
            && let Ok((mut c0, mut c1)) = rest.split_at_col_mut(1)
            && let (Some(s0), Some(s1)) = (
                c0.col_slice_mut($i0, 0, $len),
                c1.col_slice_mut($i0, 0, $len),
            )
        {
            let $cols = [s0, s1];
            Some($body)
        } else {
            None
        }
    }};
}

/// Dispatch a const-generic `W in 1..=8` body over disjoint column slices of `$c`.
macro_rules! dispatch_cols_w {
    ($c:expr, $i0:expr, $j0:expr, $len:expr, $w_val:expr, |$w:ident, $cols:ident| $body:expr) => {{
        macro_rules! __arm {
            ($n:tt) => {{
                const $w: usize = $n;
                with_cols_w!($c, $i0, $j0, $len, $n, |$cols| $body).is_some()
            }};
        }
        match $w_val {
            8 => __arm!(8),
            7 => __arm!(7),
            6 => __arm!(6),
            5 => __arm!(5),
            4 => __arm!(4),
            3 => __arm!(3),
            2 => __arm!(2),
            1 => __arm!(1),
            _ => true,
        }
    }};
}

// --- Fixed-width commit helpers (`0`-ULP identical to scalar `commit_entry`) ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_pd8(
    dst: &mut [f64; 8],
    v: __m512d,
    (av, bv): (__m512d, __m512d),
    (alpha, eff): (f64, f64),
) {
    let out = if eff == 0.0 && alpha == 1.0 {
        v
    } else if eff == 0.0 {
        _mm512_mul_pd(av, v)
    } else if eff == 1.0 {
        _mm512_fmadd_pd(av, v, loadu_pd8(dst))
    } else {
        _mm512_fmadd_pd(av, v, _mm512_mul_pd(bv, loadu_pd8(dst)))
    };
    storeu_pd8(dst, out);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_pd4(dst: &mut [f64; 4], v: __m256d, (alpha, eff): (f64, f64)) {
    let av = _mm256_set1_pd(alpha);
    let out = if eff == 0.0 && alpha == 1.0 {
        v
    } else if eff == 0.0 {
        _mm256_mul_pd(av, v)
    } else if eff == 1.0 {
        _mm256_fmadd_pd(av, v, loadu_pd4(dst))
    } else {
        _mm256_fmadd_pd(av, v, _mm256_mul_pd(_mm256_set1_pd(eff), loadu_pd4(dst)))
    };
    storeu_pd4(dst, out);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_pd2(dst: &mut [f64; 2], v: __m128d, (alpha, eff): (f64, f64)) {
    let av = _mm_set1_pd(alpha);
    let out = if eff == 0.0 && alpha == 1.0 {
        v
    } else if eff == 0.0 {
        _mm_mul_pd(av, v)
    } else if eff == 1.0 {
        _mm_fmadd_pd(av, v, loadu_pd2(dst))
    } else {
        _mm_fmadd_pd(av, v, _mm_mul_pd(_mm_set1_pd(eff), loadu_pd2(dst)))
    };
    storeu_pd2(dst, out);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_pd1(dst: &mut f64, v: f64, (alpha, eff): (f64, f64)) {
    *dst = if eff == 0.0 {
        alpha * v
    } else if eff == 1.0 {
        alpha.mul_add(v, *dst)
    } else {
        alpha.mul_add(v, eff * *dst)
    };
}

// --- Miri-clean ZMM `B` strip packer (`kc x w`, `w <= 8`) with optional fused `CHECK` ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn pack_b_strip_512<const CHECK: bool>(
    b: MatRef<'_, f64>,
    (k0, kc, j0, w): (usize, usize, usize, usize),
    dst: &mut [[f64; NR_512]],
) -> bool {
    let dst = &mut dst[..kc];
    let (neg767, mut flag) = (_mm512_set1_epi64(-(767_i64 << 52)), _mm512_setzero_si512());
    if w == NR_512 {
        if let Some((data, ldb)) = b.try_strided_row_major() {
            for (p, row_dst) in dst.iter_mut().enumerate() {
                let off = (k0 + p) * ldb + j0;
                let v = loadu_pd8(&data[off..off + NR_512].as_chunks::<8>().0[0]);
                if CHECK {
                    flag = accum_ord_flag(flag, v, neg767);
                }
                storeu_pd8(row_dst, v);
            }
            return !CHECK
                || ord_flag_ok_512(flag)
                || dst.as_flattened().iter().all(|&v| ordinary(v));
        }
        if let Some((data, ldb)) = b.try_strided_col_major() {
            let base = j0 * ldb + k0;
            let cols: [&[f64]; NR_512] = std::array::from_fn(|d| &data[base + d * ldb..][..kc]);
            let cc: [&[[f64; 8]]; NR_512] = std::array::from_fn(|d| cols[d].as_chunks::<8>().0);
            let kc8 = (kc / 8) * 8;
            for (blk, out8) in dst[..kc8].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let rows = transpose8x8_from(|d| loadu_pd8(&cc[d][blk]));
                for (row_dst, &rv) in out8.iter_mut().zip(&rows) {
                    if CHECK {
                        flag = accum_ord_flag(flag, rv, neg767);
                    }
                    storeu_pd8(row_dst, rv);
                }
            }
            for (p, row_dst) in dst.iter_mut().enumerate().skip(kc8) {
                *row_dst = std::array::from_fn(|d| cols[d][p]);
                if CHECK {
                    flag = accum_ord_flag(flag, loadu_pd8(row_dst), neg767);
                }
            }
            return !CHECK
                || ord_flag_ok_512(flag)
                || dst.as_flattened().iter().all(|&v| ordinary(v));
        }
    }
    let mut all_ok = true;
    for (p, row_dst) in dst.iter_mut().enumerate() {
        *row_dst = [0.0; NR_512];
        for (d, slot) in row_dst[..w].iter_mut().enumerate() {
            let v = b[(k0 + p, j0 + d)];
            if CHECK {
                all_ok &= ordinary(v);
            }
            *slot = v;
        }
    }
    all_ok
}

// --- Zero-pack `ColMajor` `A` × packed `B` sweep (`16xW` + Miri-clean `(8+4+2+1)xW` tail) ---

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn col_a_sweep_w<const W: usize>(
    a_data: &[f64],
    lda: usize,
    (r_base, mr, p0): (usize, usize, usize),
    pb: &[[f64; NR_512]],
    mut cols: [&mut [f64]; W],
    ab: (f64, f64),
) {
    let vecs = (_mm512_set1_pd(ab.0), _mm512_set1_pd(ab.1));
    let mut r = 0_usize;
    while r + 16 <= mr {
        let a_row = r_base + r;
        let mut acc = [(_mm512_setzero_pd(), _mm512_setzero_pd()); W];
        for (dp, bp) in pb.iter().enumerate() {
            let off = (p0 + dp) * lda + a_row;
            let ac = a_data[off..off + 16].as_chunks::<8>().0;
            let (a0, a1) = (loadu_pd8(&ac[0]), loadu_pd8(&ac[1]));
            for (ac_c, &bv) in acc.iter_mut().zip(&bp[..W]) {
                let b = _mm512_set1_pd(bv);
                ac_c.0 = _mm512_fmadd_pd(a0, b, ac_c.0);
                ac_c.1 = _mm512_fmadd_pd(a1, b, ac_c.1);
            }
        }
        for (col, (lo, hi)) in cols.iter_mut().zip(acc) {
            let ch = col[r..r + 16].as_chunks_mut::<8>().0;
            commit_pd8(&mut ch[0], lo, vecs, ab);
            commit_pd8(&mut ch[1], hi, vecs, ab);
        }
        r += 16;
    }
    let rem = mr - r;
    if (rem & 8) != 0 {
        let a_row = r_base + r;
        let mut acc = [_mm512_setzero_pd(); W];
        for (dp, bp) in pb.iter().enumerate() {
            let off = (p0 + dp) * lda + a_row;
            let a0 = loadu_pd8(&a_data[off..off + 8].as_chunks::<8>().0[0]);
            for (ac_c, &bv) in acc.iter_mut().zip(&bp[..W]) {
                *ac_c = _mm512_fmadd_pd(a0, _mm512_set1_pd(bv), *ac_c);
            }
        }
        for (col, v) in cols.iter_mut().zip(acc) {
            commit_pd8(&mut col[r..r + 8].as_chunks_mut::<8>().0[0], v, vecs, ab);
        }
        r += 8;
    }
    if (rem & 4) != 0 {
        let a_row = r_base + r;
        let mut acc = [_mm256_setzero_pd(); W];
        for (dp, bp) in pb.iter().enumerate() {
            let off = (p0 + dp) * lda + a_row;
            let a0 = loadu_pd4(&a_data[off..off + 4].as_chunks::<4>().0[0]);
            for (ac_c, &bv) in acc.iter_mut().zip(&bp[..W]) {
                *ac_c = _mm256_fmadd_pd(a0, _mm256_set1_pd(bv), *ac_c);
            }
        }
        for (col, v) in cols.iter_mut().zip(acc) {
            commit_pd4(&mut col[r..r + 4].as_chunks_mut::<4>().0[0], v, ab);
        }
        r += 4;
    }
    if (rem & 2) != 0 {
        let a_row = r_base + r;
        let mut acc = [_mm_setzero_pd(); W];
        for (dp, bp) in pb.iter().enumerate() {
            let off = (p0 + dp) * lda + a_row;
            let a0 = loadu_pd2(&a_data[off..off + 2].as_chunks::<2>().0[0]);
            for (ac_c, &bv) in acc.iter_mut().zip(&bp[..W]) {
                *ac_c = _mm_fmadd_pd(a0, _mm_set1_pd(bv), *ac_c);
            }
        }
        for (col, v) in cols.iter_mut().zip(acc) {
            commit_pd2(&mut col[r..r + 2].as_chunks_mut::<2>().0[0], v, ab);
        }
        r += 2;
    }
    if (rem & 1) != 0 {
        let a_row = r_base + r;
        let mut acc = [0.0_f64; W];
        for (dp, bp) in pb.iter().enumerate() {
            let av = a_data[(p0 + dp) * lda + a_row];
            for (ac_c, &bv) in acc.iter_mut().zip(&bp[..W]) {
                *ac_c = av.mul_add(bv, *ac_c);
            }
        }
        for (col, v) in cols.iter_mut().zip(acc) {
            commit_pd1(&mut col[r], v, ab);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn dispatch_col_a_strip(
    c: &mut MatMut<'_, f64>,
    (a_data, lda): (&[f64], usize),
    (c_r0, a_r0, mr, j0, w, p0): (usize, usize, usize, usize, usize, usize),
    pb: &[[f64; NR_512]],
    ab: (f64, f64),
) -> bool {
    dispatch_cols_w!(c, c_r0, j0, mr, w, |W, cols| {
        col_a_sweep_w::<W>(a_data, lda, (a_r0, mr, p0), pb, cols, ab);
    })
}

// --- Target 1A: `tall_l1_b_avx512` (zero-workspace, L1d-stack-packed `B`, streaming `ColMajor` `A`) ---

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn tall_l1_b_avx512_inner<const CHECK: bool>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    a_cm: (&[f64], usize),
    b: MatRef<'_, f64>,
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let mut b_stack = [[0.0_f64; NR_512]; L1D_PACK_B_F64 / NR_512];
    let n_strips = n.div_ceil(NR_512);

    if CHECK {
        let kc0 = k.min(KC);
        for s in 0..n_strips {
            let j0 = s * NR_512;
            let w = (n - j0).min(NR_512);
            if !pack_b_strip_512::<true>(b, (0, kc0, j0, w), &mut b_stack[s * kc0..(s + 1) * kc0]) {
                return false;
            }
        }
        if k > KC {
            let Ok(b_rem) = b.subrows(KC, k - KC) else {
                return false;
            };
            if !is_ordinary_mat_avx512_inner(b_rem) {
                return false;
            }
        }
        if !is_ordinary_mat_avx512_inner(a)
            || (beta != 0.0 && !is_ordinary_mat_avx512_inner(c.as_ref()))
        {
            return false;
        }
    }

    for p0 in (0..k).step_by(KC) {
        let kc = (k - p0).min(KC);
        let eff = if p0 == 0 { beta } else { 1.0 };
        if !(CHECK && p0 == 0) {
            for s in 0..n_strips {
                let j0 = s * NR_512;
                let w = (n - j0).min(NR_512);
                pack_b_strip_512::<false>(b, (p0, kc, j0, w), &mut b_stack[s * kc..(s + 1) * kc]);
            }
        }
        for i0 in (0..m).step_by(TALL_ROW_BLOCK) {
            let ib = (m - i0).min(TALL_ROW_BLOCK);
            for s in 0..n_strips {
                let j0 = s * NR_512;
                let w = (n - j0).min(NR_512);
                if !dispatch_col_a_strip(
                    c,
                    a_cm,
                    (i0, i0, ib, j0, w, p0),
                    &b_stack[s * kc..(s + 1) * kc],
                    (alpha, eff),
                ) {
                    return false;
                }
            }
        }
    }
    true
}

// --- Target 1B: Medium & All-8-Layout-Triple ZMM Direct/Stack-Tiled GEMM ---

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn medium_col_a_avx512_inner<const CHECK: bool, const K_CAP: usize>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    a_cm: (&[f64], usize),
    b: MatRef<'_, f64>,
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    if CHECK
        && (!is_ordinary_mat_avx512_inner(a)
            || !is_ordinary_mat_avx512_inner(b)
            || (beta != 0.0 && !is_ordinary_mat_avx512_inner(c.as_ref())))
    {
        return false;
    }
    let mut b_strip = [[0.0_f64; NR_512]; K_CAP];
    for j0 in (0..n).step_by(NR_512) {
        let w = (n - j0).min(NR_512);
        pack_b_strip_512::<false>(b, (0, k, j0, w), &mut b_strip[..k]);
        if !dispatch_col_a_strip(c, a_cm, (0, 0, m, j0, w, 0), &b_strip[..k], (alpha, beta)) {
            return false;
        }
    }
    true
}

/// Pack `mr` (`<= 16`) rows of `RowMajor` `A` into contiguous `[[f64; 16]; k]` via `8x8` ZMM
/// transposes so `medium_row_a_avx512_inner` reuses `col_a_sweep_w` with `0` L1d set conflicts.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn pack_row_a_strip_512(
    (a_data, rsa): (&[f64], usize),
    (ir, mr, k): (usize, usize, usize),
    dst: &mut [[f64; MR_512]],
) {
    let k8 = (k / 8) * 8;
    let dst = &mut dst[..k];
    let halves = mr / 8;
    if mr < MR_512 {
        dst.fill([0.0; MR_512]);
    }
    for half in 0..halves {
        let rows: [&[f64]; 8] = std::array::from_fn(|d| &a_data[(ir + half * 8 + d) * rsa..][..k]);
        let rc: [&[[f64; 8]]; 8] = std::array::from_fn(|d| rows[d].as_chunks::<8>().0);
        for (blk, out8) in dst[..k8].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let t = transpose8x8_from(|d| loadu_pd8(&rc[d][blk]));
            for (slot, &v) in out8.iter_mut().zip(&t) {
                storeu_pd8(&mut slot.as_chunks_mut::<8>().0[half], v);
            }
        }
        for (p, slot) in dst.iter_mut().enumerate().skip(k8) {
            slot.as_chunks_mut::<8>().0[half] = std::array::from_fn(|d| rows[d][p]);
        }
    }
    for d in (halves * 8)..mr {
        let row = &a_data[(ir + d) * rsa..][..k];
        for (slot, &v) in dst.iter_mut().zip(row) {
            slot[d] = v;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn medium_row_a_avx512_inner<const CHECK: bool, const K_CAP: usize, const B_CAP: usize>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    a_rm: (&[f64], usize),
    b: MatRef<'_, f64>,
) -> bool {
    if CHECK
        && (!is_ordinary_mat_avx512_inner(a)
            || !is_ordinary_mat_avx512_inner(b)
            || (beta != 0.0 && !is_ordinary_mat_avx512_inner(c.as_ref())))
    {
        return false;
    }
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let n_strips = n.div_ceil(NR_512);
    let mut a_tile = [[0.0_f64; MR_512]; K_CAP];
    let mut b_stack = [[0.0_f64; NR_512]; B_CAP];
    let b_fits = n_strips.saturating_mul(k) <= b_stack.len();
    if b_fits {
        for s in 0..n_strips {
            let j0 = s * NR_512;
            let w = (n - j0).min(NR_512);
            pack_b_strip_512::<false>(b, (0, k, j0, w), &mut b_stack[s * k..(s + 1) * k]);
        }
    }
    for ir in (0..m).step_by(MR_512) {
        let mr = (m - ir).min(MR_512);
        pack_row_a_strip_512(a_rm, (ir, mr, k), &mut a_tile[..k]);
        let a_flat = a_tile[..k].as_flattened();
        for s in 0..n_strips {
            let j0 = s * NR_512;
            let w = (n - j0).min(NR_512);
            let pb = if b_fits {
                &b_stack[s * k..(s + 1) * k]
            } else {
                pack_b_strip_512::<false>(b, (0, k, j0, w), &mut b_stack[..k]);
                &b_stack[..k]
            };
            if !dispatch_col_a_strip(
                c,
                (a_flat, MR_512),
                (ir, 0, mr, j0, w, 0),
                pb,
                (alpha, beta),
            ) {
                return false;
            }
        }
    }
    true
}

/// Unified entry point for Target 1A (`tall_l1_b_avx512`) and Target 1B (`N = 31..96` all-8-layout
/// ZMM direct/stack-tiled GEMM). `CHECK = true` validates all active inputs before mutating `c`;
/// `allow_tall = false` caps medium work at `<= 1M` FMAs for `try_overwrite`.
#[inline]
pub(super) fn try_gemm_direct_avx512<const CHECK: bool>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    allow_tall: bool,
) -> bool {
    let (orig_m, orig_n, k) = (c.nrows(), c.ncols(), a.ncols());
    if orig_m.max(orig_n).max(k) <= L1D_UNPACKLESS_ZMM_FLOOR
        || orig_m == 0
        || orig_n == 0
        || k == 0
        || alpha == 0.0
        || a.nrows() != orig_m
        || b.nrows() != k
        || b.ncols() != orig_n
        || !has_avx512()
    {
        return false;
    }
    if CHECK && (!ordinary(alpha) || (beta != 0.0 && !ordinary(beta))) {
        return false;
    }
    let flip = !c.is_col_major() && c.is_row_major() && (orig_n <= 1 || c.col_stride() == 1);
    let (mut c_work, a, b) = if flip {
        (
            c.reborrow_mut().transpose_mut(),
            b.transpose(),
            a.transpose(),
        )
    } else {
        (c.reborrow_mut(), a, b)
    };
    let (m, n) = (c_work.nrows(), c_work.ncols());
    if !c_work.is_col_major() || (m > 1 && c_work.row_stride() != 1) {
        return false;
    }
    let work_fmas = (m as u128)
        .saturating_mul(n as u128)
        .saturating_mul(k as u128);
    let heavy = cpuid_has_heavy_avx512_license();

    if allow_tall
        && m >= 4 * MR_512
        && (!heavy || work_fmas >= 32_768)
        && round_up_tile::<NR_512>(n).saturating_mul(k.min(KC)) <= L1D_PACK_B_F64
        && let Some(a_cm) = a.try_strided_col_major()
    {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; shapes and strides checked.
        return unsafe { tall_l1_b_avx512_inner::<CHECK>(beta, &mut c_work, alpha, a, a_cm, b) };
    }

    let min_work = if heavy { 32_768_u128 } else { 8_192_u128 };
    let in_medium = k <= KC
        && work_fmas >= min_work
        && ((m <= 128 && n <= 128 && (allow_tall || work_fmas <= 1_048_576))
            || (allow_tall
                && m <= 64
                && k <= 64
                && m * k <= 8_192
                && a.try_strided_col_major().is_some()));
    if !in_medium {
        return false;
    }
    if let Some(a_cm) = a.try_strided_col_major() {
        if k <= MEDIUM_SMALL_K {
            // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `k <= MEDIUM_SMALL_K`.
            return unsafe {
                medium_col_a_avx512_inner::<CHECK, MEDIUM_SMALL_K>(
                    beta,
                    &mut c_work,
                    alpha,
                    a,
                    a_cm,
                    b,
                )
            };
        }
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `k <= KC` and strides checked.
        return unsafe {
            medium_col_a_avx512_inner::<CHECK, KC>(beta, &mut c_work, alpha, a, a_cm, b)
        };
    }
    if let Some(a_rm) = a.try_strided_row_major() {
        if k <= MEDIUM_SMALL_K {
            // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `k <= MEDIUM_SMALL_K`.
            return unsafe {
                medium_row_a_avx512_inner::<CHECK, MEDIUM_SMALL_K, MEDIUM_SMALL_B_ROWS>(
                    beta,
                    &mut c_work,
                    alpha,
                    a,
                    a_rm,
                    b,
                )
            };
        }
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `k <= KC` and strides checked.
        return unsafe {
            medium_row_a_avx512_inner::<CHECK, KC, { L1D_PACK_B_F64 / NR_512 }>(
                beta,
                &mut c_work,
                alpha,
                a,
                a_rm,
                b,
            )
        };
    }
    false
}

#[inline]
pub(super) fn try_gemm_direct_checked_avx512(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
) -> bool {
    #[cfg(feature = "rayon")]
    if resolve_avx512_workers(c, c.nrows(), c.ncols(), a.ncols(), false, par).1 > 1 {
        return false;
    }
    #[cfg(not(feature = "rayon"))]
    let _ = par;
    try_gemm_direct_avx512::<true>(beta, c, alpha, a, b, true)
}

#[inline]
pub(super) fn try_gemm_direct_unchecked_avx512(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
) -> bool {
    #[cfg(feature = "rayon")]
    if resolve_avx512_workers(c, c.nrows(), c.ncols(), a.ncols(), false, par).1 > 1 {
        return false;
    }
    #[cfg(not(feature = "rayon"))]
    let _ = par;
    try_gemm_direct_avx512::<false>(beta, c, alpha, a, b, true)
}

#[cfg(feature = "rayon")]
pub(super) fn try_fused_checked_par_avx512(
    (beta, alpha): (f64, f64),
    c: MatMut<'_, f64>,
    (a, b): (MatRef<'_, f64>, MatRef<'_, f64>),
    (mc_cap, nc_cap, workers): (usize, usize, usize),
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let (_, w_cap, shared_span, _, _, total) =
        par_shared_col_layout_512(m, n, k, mc_cap, nc_cap, workers, false);
    let Ok(frame) = ws.packing_frame(total) else {
        return false;
    };
    let Ok((scratch, _)) = frame.try_alloc::<f64>(total) else {
        return false;
    };
    let (kc0, span0, args) = (
        k.min(KC),
        m.min(shared_span),
        GemmArgs(alpha, beta, a, b, None),
    );
    let sub_ok = |mat: MatRef<'_, f64>, r0, c0, mr, nc| {
        mr == 0
            || nc == 0
            || mat
                .submatrix(r0, c0, mr, nc)
                .is_ok_and(is_ordinary_mat_avx512)
    };
    run_shared_par_checked_16x8(
        c,
        k,
        (mc_cap, nc_cap),
        par,
        workers,
        scratch,
        |w, strip0, strip_cnt, s_buf, task_opt| {
            let mut ok = true;
            if strip_cnt > 0 {
                let r0 = strip0 * MR_512;
                let mr = (span0 - r0).min(strip_cnt * MR_512);
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
                ok &= unsafe { pack_a_panel_avx512::<true>(a, (r0, mr, 0, kc0), s_buf) };
                if ok && k > KC {
                    ok &= sub_ok(a, r0, KC, mr, k - KC);
                }
            }
            if ok && span0 < m {
                let rem = m - span0;
                let (r_lo, r_hi) = (
                    span0 + (w * rem) / workers,
                    span0 + ((w + 1) * rem) / workers,
                );
                ok &= sub_ok(a, r_lo, 0, r_hi - r_lo, k);
            }
            if ok && let Some((t_off, c_task, l_buf)) = task_opt {
                let task_len = c_task.ncols();
                let tb0 = task_len.min(w_cap.max(1));
                let pb0 = packed_panel_elems::<NR_512>(tb0, kc0);
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
                ok &= unsafe {
                    pack_b_panel_avx512::<true>(b, None, (0, kc0, t_off, tb0), &mut l_buf[..pb0])
                };
                if ok && tb0 < task_len {
                    ok &= sub_ok(b, 0, t_off + tb0, kc0, task_len - tb0);
                }
                if ok && k > KC {
                    ok &= sub_ok(b, KC, t_off, k - KC, task_len);
                }
                if ok && beta != 0.0 {
                    ok &= is_ordinary_mat_avx512(c_task.as_ref());
                }
            }
            ok
        },
        |p0, kc, s0, s_len, dst| {
            // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
            unsafe { pack_a_panel_avx512::<false>(a, (s0, s_len, p0, kc), dst) };
        },
        |pk, blk, task, sp, lp, prepacked| {
            // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
            unsafe {
                compute_shared_task_avx512::<TRI_NONE, true>(
                    args,
                    (mc_cap, w_cap, false, prepacked),
                    pk,
                    blk,
                    task,
                    sp,
                    lp,
                );
            }
        },
    )
    .unwrap_or(false)
}

// --- Zero-Staging Left-TRSM `ColMajor` Update (`B[dst..] -= A_off * B[src..]`) ---

fn trsm_left_update_packed_avx512(
    b: &mut MatMut<'_, f64>,
    (src_row, k, dst_row, rows): (usize, usize, usize, usize),
    a_off: MatRef<'_, f64>,
    ws: &mut Workspace,
) -> Result<bool> {
    let n = b.ncols();
    let (mc_cap, nc_cap) = cache_blocking_avx512();
    let seq_elems = seq_scratch_elems_512(mc_cap, nc_cap, rows, n, k);
    let frame = ws.try_scope(Workspace::bytes_for::<f64>(seq_elems)?)?;
    let (scratch, _) = frame.try_alloc::<f64>(seq_elems)?;
    let max_kc = k.min(KC);
    let (max_mc, max_nc) =
        effective_panel_caps_512((mc_cap, nc_cap), rows, n, max_kc, scratch.len());
    let pa_cap = packed_panel_elems::<MR_512>(max_mc, max_kc).next_multiple_of(8);
    let pb_cap = packed_panel_elems::<NR_512>(max_nc, max_kc).next_multiple_of(8);
    if pa_cap + L1D_PHASE_PAD_F64 + pb_cap > scratch.len() {
        return Ok(false);
    }
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[L1D_PHASE_PAD_F64..L1D_PHASE_PAD_F64 + pb_cap];
    for j0 in (0..n).step_by(max_nc.max(1)) {
        let nc = (n - j0).min(max_nc.max(1));
        for p0 in (0..k).step_by(KC) {
            let kc = (k - p0).min(KC);
            let pb_used = packed_panel_elems::<NR_512>(nc, kc);
            {
                let b_src = b.as_ref().submatrix(src_row + p0, j0, kc, nc)?;
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at caller.
                unsafe {
                    pack_b_panel_avx512::<false>(
                        b_src,
                        None,
                        (0, kc, 0, nc),
                        &mut pack_b[..pb_used],
                    )
                };
            }
            let mut c_dst = b.reborrow_mut().submatrix_mut(dst_row, j0, rows, nc)?;
            for i0 in (0..rows).step_by(max_mc) {
                let mc = (rows - i0).min(max_mc);
                let pa_used = packed_panel_elems::<MR_512>(mc, kc);
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at caller.
                unsafe {
                    pack_a_panel_avx512::<false>(a_off, (i0, mc, p0, kc), &mut pack_a[..pa_used])
                };
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at caller.
                unsafe {
                    compute_panel_16x8::<TRI_NONE>(
                        &mut c_dst,
                        [i0, 0, 0, 0, mc, nc, kc],
                        (-1.0, 1.0, p0 == 0),
                        &pack_a[..pa_used],
                        &pack_b[..pb_used],
                    );
                }
            }
        }
    }
    Ok(true)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trsm_left_split_w<const W: usize>(
    cols: [&mut [f64]; W],
    (src_row, k, dst_row, rows): (usize, usize, usize, usize),
    (a_data, lda): (&[f64], usize),
    b_strip: &mut [[f64; NR_512]],
) {
    let mut src_cols = [&[][..]; W];
    let mut dst_cols: [&mut [f64]; W] = std::array::from_fn(|_| &mut [][..]);
    for (idx, col) in cols.into_iter().enumerate() {
        if src_row < dst_row {
            let (top, bot) = col.split_at_mut(dst_row);
            src_cols[idx] = &top[src_row..src_row + k];
            dst_cols[idx] = &mut bot[..rows];
        } else {
            let (top, bot) = col.split_at_mut(src_row);
            dst_cols[idx] = &mut top[dst_row..dst_row + rows];
            src_cols[idx] = &bot[..k];
        }
    }
    if W == NR_512 {
        let cc: [&[[f64; 8]]; NR_512] =
            std::array::from_fn(|d| src_cols[d.min(W - 1)][..k].as_chunks::<8>().0);
        let kc8 = (k / 8) * 8;
        for (blk, out8) in b_strip[..kc8].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let t = transpose8x8_from(|d| loadu_pd8(&cc[d][blk]));
            for (row_dst, &rv) in out8.iter_mut().zip(&t) {
                storeu_pd8(row_dst, rv);
            }
        }
        for (p, row_dst) in b_strip[..k].iter_mut().enumerate().skip(kc8) {
            *row_dst = std::array::from_fn(|d| src_cols[d.min(W - 1)][p]);
        }
    } else {
        for (p, row_dst) in b_strip[..k].iter_mut().enumerate() {
            *row_dst = [0.0; NR_512];
            for (slot, sc) in row_dst[..W].iter_mut().zip(&src_cols) {
                *slot = sc[p];
            }
        }
    }
    col_a_sweep_w::<W>(a_data, lda, (0, rows, 0), b_strip, dst_cols, (-1.0, 1.0));
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trsm_left_col_direct_inner(
    b: &mut MatMut<'_, f64>,
    dims: (usize, usize, usize, usize),
    a_cm: (&[f64], usize),
) -> bool {
    let (m, n, k) = (b.nrows(), b.ncols(), dims.1);
    let mut b_strip = [[0.0_f64; NR_512]; KC];
    for j0 in (0..n).step_by(NR_512) {
        let w = (n - j0).min(NR_512);
        if !dispatch_cols_w!(b, 0, j0, m, w, |W, cols| {
            trsm_left_split_w::<W>(cols, dims, a_cm, &mut b_strip[..k]);
        }) {
            return false;
        }
    }
    true
}

/// Zero-staging left-TRSM off-diagonal update `b[dst_row..+rows, ..] -= a_off * b[src_row..+k, ..]`
/// on `ColMajor` `b` for AVX-512, eliminating the `O(N^2 log N)` staging `memcpy`.
pub(crate) fn try_trsm_left_update_avx512(
    b: &mut MatMut<'_, f64>,
    (src_row, k, dst_row, rows): (usize, usize, usize, usize),
    a_off: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<bool> {
    if !has_avx512()
        || !b.is_col_major()
        || (b.nrows() > 1 && b.row_stride() != 1)
        || rows == 0
        || k == 0
        || b.ncols() == 0
    {
        return Ok(false);
    }
    #[cfg(feature = "rayon")]
    if super::packing_par::resolve_blis_par_slabs(
        rows,
        b.ncols(),
        k,
        false,
        par,
        rows.max(b.ncols()),
    ) > 1
    {
        return Ok(false);
    }
    #[cfg(not(feature = "rayon"))]
    let _ = par;

    if rows <= 128
        && k <= KC
        && let Some(a_cm) = a_off.try_strided_col_major()
    {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; `src_row` and `dst_row` are disjoint.
        if unsafe { trsm_left_col_direct_inner(b, (src_row, k, dst_row, rows), a_cm) } {
            return Ok(true);
        }
    }
    trsm_left_update_packed_avx512(b, (src_row, k, dst_row, rows), a_off, ws)
}

// --- Right-TRSM `16 x 8` + `8 x 8` + `4 x 8` AVX-512 Panel Solver ---

/// Right-side transposed lower triangular panel solver ($X L^\top = B$, `b.ncols() <= 64`) using
/// `16 x 8` ZMM interior tiles plus `8 x 8` ZMM and `4 x 8` YMM row fringe tiles.
pub(super) fn trsm_panel_avx512(l: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    if b.nrows() < 4
        || b.ncols() < NR_512
        || !b.is_col_major()
        || b.ncols() > super::TRSM_PANEL_MAX
        || !has_avx512()
    {
        return Ok((0, 0));
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA above; slices are disjoint and bounded.
    unsafe { trsm_panel_avx512_inner(l, b) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trsm_panel_avx512_inner(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    let full = (b.ncols() / NR_512) * NR_512;
    let rows16 = (b.nrows() / MR_512) * MR_512;
    let rem16 = b.nrows() - rows16;
    let (do_8, do_4) = ((rem16 & 8) != 0, (rem16 & 4) != 0);
    let r4_start = rows16 + if do_8 { 8 } else { 0 };
    let rows_done = r4_start + if do_4 { 4 } else { 0 };
    let mut coeffs = [[0.0_f64; NR_512]; super::TRSM_PANEL_MAX];
    let strip_err = || linearspan_core::Error::InvalidInput {
        detail: "expected eight contiguous TRSM column strips".to_owned(),
    };

    for j in (0..full).step_by(NR_512) {
        for (p, line) in coeffs[..j + NR_512].iter_mut().enumerate() {
            for (r, slot) in line.iter_mut().enumerate().skip(p.saturating_sub(j)) {
                *slot = -l[(j + r, p)];
            }
        }
        let (prior, mut rhs) = b.reborrow_mut().split_at_col_mut(j)?;
        let (ld, x) = (prior.col_stride(), prior.as_ref().as_storage_slice());

        for i in (0..rows16).step_by(MR_512) {
            with_col_slices_8_mut(&mut rhs, i, 0, MR_512, |cols| {
                let mut acc = [(_mm512_setzero_pd(), _mm512_setzero_pd()); NR_512];
                for (ac, col_s) in acc.iter_mut().zip(cols.iter()) {
                    let ch = col_s.as_chunks::<8>().0;
                    *ac = (loadu_pd8(&ch[0]), loadu_pd8(&ch[1]));
                }
                for (p, line) in coeffs[..j].iter().enumerate() {
                    let ac = x[i + p * ld..i + p * ld + MR_512].as_chunks::<8>().0;
                    let (a0, a1) = (loadu_pd8(&ac[0]), loadu_pd8(&ac[1]));
                    for (ac_c, &lv) in acc.iter_mut().zip(line) {
                        let bv = _mm512_set1_pd(lv);
                        ac_c.0 = _mm512_fmadd_pd(a0, bv, ac_c.0);
                        ac_c.1 = _mm512_fmadd_pd(a1, bv, ac_c.1);
                    }
                }
                for c in 0..NR_512 {
                    let row = &coeffs[j + c];
                    let d = _mm512_set1_pd(-row[c]);
                    let (lo, hi) = (_mm512_div_pd(acc[c].0, d), _mm512_div_pd(acc[c].1, d));
                    let ch = cols[c].as_chunks_mut::<8>().0;
                    storeu_pd8(&mut ch[0], lo);
                    storeu_pd8(&mut ch[1], hi);
                    for (acc_r, &coeff) in acc[c + 1..].iter_mut().zip(&row[c + 1..]) {
                        let t = _mm512_set1_pd(coeff);
                        acc_r.0 = _mm512_fmadd_pd(lo, t, acc_r.0);
                        acc_r.1 = _mm512_fmadd_pd(hi, t, acc_r.1);
                    }
                }
            })
            .ok_or_else(strip_err)?;
        }
        if do_8 {
            with_col_slices_8_mut(&mut rhs, rows16, 0, 8, |cols| {
                let mut acc = [_mm512_setzero_pd(); NR_512];
                for (ac, col_s) in acc.iter_mut().zip(cols.iter()) {
                    *ac = loadu_pd8(&col_s.as_chunks::<8>().0[0]);
                }
                for (p, line) in coeffs[..j].iter().enumerate() {
                    let a0 =
                        loadu_pd8(&x[rows16 + p * ld..rows16 + p * ld + 8].as_chunks::<8>().0[0]);
                    for (ac_c, &lv) in acc.iter_mut().zip(line) {
                        *ac_c = _mm512_fmadd_pd(a0, _mm512_set1_pd(lv), *ac_c);
                    }
                }
                for c in 0..NR_512 {
                    let row = &coeffs[j + c];
                    let v = _mm512_div_pd(acc[c], _mm512_set1_pd(-row[c]));
                    storeu_pd8(&mut cols[c].as_chunks_mut::<8>().0[0], v);
                    for (acc_r, &coeff) in acc[c + 1..].iter_mut().zip(&row[c + 1..]) {
                        *acc_r = _mm512_fmadd_pd(v, _mm512_set1_pd(coeff), *acc_r);
                    }
                }
            })
            .ok_or_else(strip_err)?;
        }
        if do_4 {
            with_col_slices_8_mut(&mut rhs, r4_start, 0, 4, |cols| {
                let mut acc = [_mm256_setzero_pd(); NR_512];
                for (ac, col_s) in acc.iter_mut().zip(cols.iter()) {
                    *ac = loadu_pd4(&col_s.as_chunks::<4>().0[0]);
                }
                for (p, line) in coeffs[..j].iter().enumerate() {
                    let a0 = loadu_pd4(
                        &x[r4_start + p * ld..r4_start + p * ld + 4]
                            .as_chunks::<4>()
                            .0[0],
                    );
                    for (ac_c, &lv) in acc.iter_mut().zip(line) {
                        *ac_c = _mm256_fmadd_pd(a0, _mm256_set1_pd(lv), *ac_c);
                    }
                }
                for c in 0..NR_512 {
                    let row = &coeffs[j + c];
                    let v = _mm256_div_pd(acc[c], _mm256_set1_pd(-row[c]));
                    storeu_pd4(&mut cols[c].as_chunks_mut::<4>().0[0], v);
                    for (acc_r, &coeff) in acc[c + 1..].iter_mut().zip(&row[c + 1..]) {
                        *acc_r = _mm256_fmadd_pd(v, _mm256_set1_pd(coeff), *acc_r);
                    }
                }
            })
            .ok_or_else(strip_err)?;
        }
    }
    Ok((rows_done, full))
}

// --- ZMM `16 x 8` Triangular TRMM Leaves (`trmm_{lower_left,lower_t_right}_leaf_avx512`) ---

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trmm_lower_left_leaf_inner(
    out: &mut MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z_opt: Option<MatRef<'_, f64>>,
) -> bool {
    let (m, n) = out.shape();
    let mut l_pack = [[0.0_f64; MR_512]; 2 * LEAF_MAX];
    let n_row_strips = m.div_ceil(MR_512);
    for rs in 0..n_row_strips {
        let r0 = rs * MR_512;
        let mr = (m - r0).min(MR_512);
        for (p, slot) in l_pack[rs * LEAF_MAX..rs * LEAF_MAX + r0 + mr]
            .iter_mut()
            .enumerate()
        {
            for (lane, dst) in slot[..mr].iter_mut().enumerate() {
                if r0 + lane >= p {
                    *dst = l[(r0 + lane, p)];
                }
            }
        }
    }
    let mut b_strip = [[0.0_f64; NR_512]; LEAF_MAX];
    for j0 in (0..n).step_by(NR_512) {
        let w = (n - j0).min(NR_512);
        let z_src = z_opt.unwrap_or_else(|| out.as_ref());
        pack_b_strip_512::<false>(z_src, (0, m, j0, w), &mut b_strip[..m]);
        for rs in 0..n_row_strips {
            let r0 = rs * MR_512;
            let mr = (m - r0).min(MR_512);
            let p_end = r0 + mr;
            let l_flat = l_pack[rs * LEAF_MAX..rs * LEAF_MAX + p_end].as_flattened();
            if !dispatch_col_a_strip(
                out,
                (l_flat, MR_512),
                (r0, 0, mr, j0, w, 0),
                &b_strip[..p_end],
                (1.0, 0.0),
            ) {
                return false;
            }
        }
    }
    true
}

/// ZMM `16 x 8` out-of-place left lower-triangular leaf (`m <= LEAF_MAX`, `ColMajor` `out` & `z`).
pub(crate) fn try_trmm_lower_left_leaf_avx512(
    accumulate: bool,
    out: &mut MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
) -> bool {
    let (m, n) = out.shape();
    if accumulate
        || m == 0
        || m > LEAF_MAX
        || n < 8
        || !out.is_col_major()
        || (m > 1 && out.row_stride() != 1)
        || z.try_strided_col_major().is_none()
        || !has_avx512()
    {
        return false;
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; shapes and strides validated.
    unsafe { trmm_lower_left_leaf_inner(out, l, Some(z)) }
}

/// ZMM `16 x 8` in-place left lower-triangular leaf (`m <= LEAF_MAX`, `ColMajor` `z`).
pub(crate) fn try_trmm_lower_left_in_place_leaf_avx512(
    l: MatRef<'_, f64>,
    z: &mut MatMut<'_, f64>,
) -> bool {
    let (m, n) = z.shape();
    if m == 0
        || m > LEAF_MAX
        || n < 8
        || !z.is_col_major()
        || (m > 1 && z.row_stride() != 1)
        || !has_avx512()
    {
        return false;
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; shapes and strides validated.
    unsafe { trmm_lower_left_leaf_inner(z, l, None) }
}

/// Pack strictly `j >= p` of `n x n` (`n <= LEAF_MAX`) lower-triangular `L` into `8`-column strips
/// of `L^T`: `lt_pack[js * LEAF_MAX + p][d] = L[js * 8 + d, p]` (`0.0` where `p > js * 8 + d`).
#[inline]
fn pack_lower_t_for_zmm_right(l: MatRef<'_, f64>, n: usize) -> [[f64; NR_512]; 4 * LEAF_MAX] {
    let mut lt_pack = [[0.0_f64; NR_512]; 4 * LEAF_MAX];
    for js in 0..n.div_ceil(NR_512) {
        let j0 = js * NR_512;
        let w = (n - j0).min(NR_512);
        for (p, slot) in lt_pack[js * LEAF_MAX..js * LEAF_MAX + j0 + w]
            .iter_mut()
            .enumerate()
        {
            for (d, dst) in slot[..w].iter_mut().enumerate() {
                if j0 + d >= p {
                    *dst = l[(j0 + d, p)];
                }
            }
        }
    }
    lt_pack
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trmm_lower_t_right_leaf_inner(
    out: &mut MatMut<'_, f64>,
    z_cm_opt: Option<(&[f64], usize)>,
    l: MatRef<'_, f64>,
) -> bool {
    let (m, n) = out.shape();
    let lt_pack = pack_lower_t_for_zmm_right(l, n);
    if let Some(z_cm) = z_cm_opt {
        for (js, j0) in (0..n).step_by(NR_512).enumerate() {
            let w = (n - j0).min(NR_512);
            let pb = &lt_pack[js * LEAF_MAX..js * LEAF_MAX + j0 + w];
            if !dispatch_col_a_strip(out, z_cm, (0, 0, m, j0, w, 0), pb, (1.0, 0.0)) {
                return false;
            }
        }
        return true;
    }
    let mut z_tile = [0.0_f64; MR_512 * LEAF_MAX];
    for i0 in (0..m).step_by(MR_512) {
        let ib = (m - i0).min(MR_512);
        {
            let Some((zd, zcs)) = out.as_ref().try_strided_col_major() else {
                return false;
            };
            for p in 0..n {
                z_tile[p * MR_512..p * MR_512 + ib]
                    .copy_from_slice(&zd[p * zcs + i0..p * zcs + i0 + ib]);
            }
        }
        for (js, j0) in (0..n).step_by(NR_512).enumerate() {
            let w = (n - j0).min(NR_512);
            let pb = &lt_pack[js * LEAF_MAX..js * LEAF_MAX + j0 + w];
            if !dispatch_col_a_strip(
                out,
                (&z_tile, MR_512),
                (i0, 0, ib, j0, w, 0),
                pb,
                (1.0, 0.0),
            ) {
                return false;
            }
        }
    }
    true
}

/// Native `ColMajor` ZMM `16 x 8` out-of-place right transposed lower-triangular leaf (`out <- Z L^T`).
pub(crate) fn try_trmm_lower_t_right_leaf_avx512(
    out: &mut MatMut<'_, f64>,
    z: MatRef<'_, f64>,
    l: MatRef<'_, f64>,
) -> bool {
    let (m, n) = out.shape();
    if m == 0
        || n == 0
        || n > LEAF_MAX
        || !out.is_col_major()
        || (m > 1 && out.row_stride() != 1)
        || !has_avx512()
    {
        return false;
    }
    let Some(z_cm) = z.try_strided_col_major() else {
        return false;
    };
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; shapes and strides validated.
    unsafe { trmm_lower_t_right_leaf_inner(out, Some(z_cm), l) }
}

/// Native `ColMajor` ZMM `16 x 8` in-place right transposed lower-triangular leaf (`Z <- Z L^T`).
pub(crate) fn try_trmm_lower_t_right_in_place_leaf_avx512(
    l: MatRef<'_, f64>,
    z: &mut MatMut<'_, f64>,
) -> bool {
    let (m, n) = z.shape();
    if m == 0
        || n == 0
        || n > LEAF_MAX
        || !z.is_col_major()
        || (m > 1 && z.row_stride() != 1)
        || !has_avx512()
    {
        return false;
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA; shapes and strides validated.
    unsafe { trmm_lower_t_right_leaf_inner(z, None, l) }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, Par, Workspace};

    use super::{
        has_avx512, try_gemm_direct_avx512, try_trmm_lower_left_in_place_leaf_avx512,
        try_trmm_lower_left_leaf_avx512, try_trmm_lower_t_right_in_place_leaf_avx512,
        try_trmm_lower_t_right_leaf_avx512, try_trsm_left_update_avx512,
    };
    use crate::blas3::gemm_scalar_into;
    use crate::simd::x86_avx512_eft::{try_trsm_lower_diag_avx512, try_trsm_upper_diag_avx512};

    #[test]
    fn direct_tall_and_medium_all_8_layouts_match_scalar_zero_ulp() {
        if !has_avx512() {
            return;
        }
        let mut ws = Workspace::new();
        let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(19, 17, 29), (67, 9, 17)]
        } else {
            &[
                (31, 31, 31),
                (32, 32, 32),
                (33, 33, 33),
                (47, 48, 49),
                (63, 64, 65),
                (95, 96, 64),
                (79, 17, 17),
                (129, 32, 32),
                (300, 16, 64),
            ]
        };
        for &(m, n, k) in shapes {
            let a_cm = Mat::from_fn(m, k, |i, p| {
                if (i + p) % 13 == 0 {
                    -0.0
                } else {
                    (((i * 7 + p * 3) % 29) as f64 - 14.0) * 0.0625
                }
            });
            let b_cm = Mat::from_fn(k, n, |p, j| {
                (((p * 11 + j * 5) % 31) as f64 - 15.0) * 0.03125
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();

            for (a_is_rm, b_is_rm, c_is_rm) in [
                (false, false, false),
                (false, false, true),
                (false, true, false),
                (false, true, true),
                (true, false, false),
                (true, false, true),
                (true, true, false),
                (true, true, true),
            ] {
                let a = if a_is_rm {
                    a_rm.as_ref()
                } else {
                    a_cm.as_ref()
                };
                let b = if b_is_rm {
                    b_rm.as_ref()
                } else {
                    b_cm.as_ref()
                };
                for (alpha, beta) in [(1.0, 0.0), (-0.75, 0.5)] {
                    let mut c = if c_is_rm {
                        Mat::from_fn_row_major(m, n, |i, j| ((i + j) % 9) as f64 * 0.25)
                    } else {
                        Mat::from_fn(m, n, |i, j| ((i + j) % 9) as f64 * 0.25)
                    };
                    let mut want = c.clone();
                    if try_gemm_direct_avx512::<true>(beta, &mut c.as_mut(), alpha, a, b, true) {
                        gemm_scalar_into(beta, want.as_mut(), alpha, a, b, Par::Seq, &mut ws)
                            .unwrap();
                        for j in 0..n {
                            for i in 0..m {
                                assert_eq!(
                                    c[(i, j)].to_bits(),
                                    want[(i, j)].to_bits(),
                                    "({m},{n},{k}) layouts=({a_is_rm},{b_is_rm},{c_is_rm}) at ({i},{j})"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Fail-closed non-mutation on late NaN in A, B, and C.
        let (m, n, k) = if cfg!(miri) {
            (65, 9, 17)
        } else {
            (79, 17, 17)
        };
        let mut a = Mat::from_fn(m, k, |i, p| ((i + p) % 11) as f64 * 0.125);
        let mut b = Mat::from_fn(k, n, |p, j| ((p + j) % 13) as f64 * 0.125);
        let mut c = Mat::from_fn(m, n, |i, j| (i * n + j) as f64);
        let saved = c.clone();
        a[(m - 1, k - 1)] = f64::NAN;
        assert!(!try_gemm_direct_avx512::<true>(
            0.0,
            &mut c.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            true
        ));
        assert_eq!(c, saved);
        a[(m - 1, k - 1)] = 1.0;
        b[(k - 1, n - 1)] = f64::INFINITY;
        assert!(!try_gemm_direct_avx512::<true>(
            0.0,
            &mut c.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            true
        ));
        assert_eq!(c, saved);
    }

    #[test]
    fn zmm_trsm_and_trmm_leaves_match_scalar_zero_ulp() {
        if !has_avx512() {
            return;
        }
        let m = if cfg!(miri) { 13 } else { 29 };
        let n = if cfg!(miri) { 19 } else { 37 };
        let l = Mat::from_fn(m, m, |i, j| {
            if i < j {
                f64::NAN
            } else if i == j {
                3.0 + (i % 5) as f64 * 0.25
            } else {
                (((i * 3 + j * 5) % 11) as f64 - 5.0) * 0.02
            }
        });
        let u = Mat::from_fn(m, m, |i, j| if i > j { f64::NAN } else { l[(j, i)] });
        let b_orig = Mat::from_fn(m, n, |i, j| {
            if (i + j) % 17 == 0 {
                -0.0
            } else {
                (((i * 5 + j * 7) % 19) as f64 - 9.0) * 0.125
            }
        });

        let mut b_lo = b_orig.clone();
        let solved_lo = try_trsm_lower_diag_avx512(l.as_ref(), false, &mut b_lo.as_mut());
        assert_eq!(solved_lo, (n / 16) * 16);
        for j in 0..solved_lo {
            let mut col: Vec<f64> = (0..m).map(|i| b_orig[(i, j)]).collect();
            assert!(crate::blas2::trsv_lower_validated(l.as_ref(), false, &mut col).is_ok());
            for i in 0..m {
                assert_eq!(b_lo[(i, j)].to_bits(), col[i].to_bits());
            }
        }

        let mut b_up = b_orig.clone();
        let solved_up = try_trsm_upper_diag_avx512(u.as_ref(), &mut b_up.as_mut());
        assert_eq!(solved_up, (n / 16) * 16);
        for j in 0..solved_up {
            let mut col: Vec<f64> = (0..m).map(|i| b_orig[(i, j)]).collect();
            assert!(crate::blas2::trsv_upper_validated(u.as_ref(), &mut col).is_ok());
            for i in 0..m {
                assert_eq!(b_up[(i, j)].to_bits(), col[i].to_bits());
            }
        }

        let mut ws = Workspace::new();
        let mut b_upd = b_orig.clone();
        let (k_src, r_dst) = (m / 2, m - m / 2);
        let a_off = Mat::from_fn(r_dst, k_src, |i, p| ((i + p) % 9) as f64 * 0.05 - 0.2);
        assert!(
            try_trsm_left_update_avx512(
                &mut b_upd.as_mut(),
                (0, k_src, k_src, r_dst),
                a_off.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap()
        );
        for j in 0..n {
            for i in 0..r_dst {
                let mut acc = 0.0_f64;
                for p in 0..k_src {
                    acc = a_off[(i, p)].mul_add(b_orig[(p, j)], acc);
                }
                let want = (-1.0_f64).mul_add(acc, b_orig[(k_src + i, j)]);
                assert_eq!(b_upd[(k_src + i, j)].to_bits(), want.to_bits());
            }
        }

        let mut out_left = Mat::<f64>::zeros(m, n);
        assert!(try_trmm_lower_left_leaf_avx512(
            false,
            &mut out_left.as_mut(),
            l.as_ref(),
            b_orig.as_ref()
        ));
        let mut ip_left = b_orig.clone();
        assert!(try_trmm_lower_left_in_place_leaf_avx512(
            l.as_ref(),
            &mut ip_left.as_mut()
        ));
        for j in 0..n {
            for i in 0..m {
                let mut want = 0.0_f64;
                for p in 0..=i {
                    want = l[(i, p)].mul_add(b_orig[(p, j)], want);
                }
                assert_eq!(out_left[(i, j)].to_bits(), want.to_bits());
                assert_eq!(ip_left[(i, j)].to_bits(), want.to_bits());
            }
        }

        let z_right = Mat::from_fn(n, m, |i, j| (((i * 3 + j) % 15) as f64 - 7.0) * 0.125);
        let mut out_rt = Mat::<f64>::zeros(n, m);
        assert!(try_trmm_lower_t_right_leaf_avx512(
            &mut out_rt.as_mut(),
            z_right.as_ref(),
            l.as_ref()
        ));
        let mut ip_rt = z_right.clone();
        assert!(try_trmm_lower_t_right_in_place_leaf_avx512(
            l.as_ref(),
            &mut ip_rt.as_mut()
        ));
        for j in 0..m {
            for i in 0..n {
                let mut want = 0.0_f64;
                for p in 0..=j {
                    want = z_right[(i, p)].mul_add(l[(j, p)], want);
                }
                assert_eq!(out_rt[(i, j)].to_bits(), want.to_bits());
                assert_eq!(ip_rt[(i, j)].to_bits(), want.to_bits());
            }
        }
    }
}
