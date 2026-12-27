//! Quarantined `x86_64` AVX-512 (`avx512f + avx512dq + avx512vl + fma`) BLIS `16 x 8` Level-3
//! microkernels (`gemm`, `gemmt`, `syrk`, `syrk_lower`, `syr2k_lower`, `gram_xtwx`, `trsm`).
//!
//! Register plan: `zmm0..zmm15` accumulate `16 x 8` outputs, `zmm16..zmm19` `2x`-preload `A`,
//! `zmm20..zmm21` ping-pong `vbroadcastsd` from `B`. Fixed `KC = PRODUCT_DEPTH` preserves `0`-ULP
//! parity across ISAs and `1T == NT`; masked epilogues preserve strict provenance and opposite-
//! triangle `NaN`s.

#![allow(
    unsafe_code,
    reason = "Quarantined runtime-checked x86_64 AVX-512 16x8 BLIS Level-3 microkernels, CPUID heavy-license detection, and strict-provenance-safe vector loads/stores."
)]

use std::arch::x86_64::{
    __m512d, __m512i, __mmask8, _mm512_add_epi64, _mm512_and_si512, _mm512_castpd_si512,
    _mm512_cmpeq_epi64_mask, _mm512_div_pd, _mm512_fmadd_pd, _mm512_loadu_pd,
    _mm512_mask_storeu_pd, _mm512_maskz_loadu_pd, _mm512_mul_pd, _mm512_or_si512,
    _mm512_permutexvar_pd, _mm512_set1_epi64, _mm512_set1_pd, _mm512_setr_epi64, _mm512_setzero_pd,
    _mm512_setzero_si512, _mm512_shuffle_f64x2, _mm512_storeu_pd, _mm512_unpackhi_pd,
    _mm512_unpacklo_pd,
};

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

#[cfg(not(miri))]
use super::packing::derive_blocking_for;
use super::packing::{
    KC, MICRO_KC, is_small_gemm, is_small_symmetric, pack_a_micro, pack_a_panel_tiled,
    pack_b_micro, pack_b_panel_tiled, pack_b_weighted_micro, pack_b_weighted_panel_tiled,
    packed_panel_elems,
};
#[cfg(miri)]
use super::packing::{MC_MIN, NC_MIN};
use super::packing_par::{
    L1D_PHASE_PAD_F64, TRI_LOWER, TRI_NONE, TRI_UPPER, active_col_rows, avx512_scratch_elems_for,
    check_unpacked_ordinary_512, effective_panel_caps_512, mirror_lower_to_upper,
    scale_or_zero_mode, seq_scratch_elems_512, tile_is_full_rect, tri_ir_bounds,
    tri_rect_bounds_16x8, use_avx512_blas3_for, with_col_slices_8_mut,
};
#[cfg(feature = "rayon")]
use super::packing_par::{
    mirror_columns_par, par_shared_col_layout_512, par_shared_row_layout_512,
    resolve_avx512_workers, resolve_lower_slabs, run_shared_par_16x8,
};
use super::x86_avx512_blas12::try_ordinary_slice_avx512;
use crate::blas3::scale_or_zero_symmetric;
use crate::products::ordinary;

const MR_512: usize = 16;
const NR_512: usize = 8;

/// Runtime check for `x86_64` AVX-512 Foundation + DQ + VL + FMA support (no `avx512bw`).
#[inline]
#[must_use]
pub(super) fn has_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("fma")
}

/// Portable CPUID check for Intel Skylake-SP / Cascade Lake / Cooper Lake (`GenuineIntel &&
/// family == 6 && model == 0x55`) carrying a heavy 512-bit P2 frequency license.
#[inline]
#[must_use]
pub(super) fn cpuid_has_heavy_avx512_license() -> bool {
    if cfg!(any(miri, target_env = "sgx")) {
        return false;
    }
    static HEAVY_LICENSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HEAVY_LICENSE.get_or_init(|| {
        #[allow(unused_unsafe, reason = "__cpuid is unsafe on MSRV 1.89")]
        // SAFETY: x86_64 supports CPUID and Miri/SGX are excluded above; register-only.
        let leaf = |id| unsafe { std::arch::x86_64::__cpuid(id) };
        let i = leaf(0);
        if i.eax < 1
            || [i.ebx, i.edx, i.ecx].map(u32::to_le_bytes) != [*b"Genu", *b"ineI", *b"ntel"]
        {
            return false;
        }
        let sig = leaf(1).eax;
        let (bf, ef, bm, em) = (
            (sig >> 8) & 15,
            (sig >> 20) & 255,
            (sig >> 4) & 15,
            (sig >> 16) & 15,
        );
        let fam = if bf == 0x0f { bf + ef } else { bf };
        let model = if bf == 6 || bf == 0x0f {
            (em << 4) | bm
        } else {
            bm
        };
        fam == 6 && model == 0x55
    })
}

#[inline]
#[must_use]
fn cache_blocking_avx512() -> (usize, usize) {
    #[cfg(miri)]
    {
        (MC_MIN, NC_MIN)
    }
    #[cfg(not(miri))]
    {
        static BLOCKING_512: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
        *BLOCKING_512.get_or_init(|| {
            let (l2, l3) = super::x86_avx2_direct::detect_cache_sizes();
            derive_blocking_for(MR_512, NR_512, l2, l3)
        })
    }
}

#[inline]
#[must_use]
pub(super) fn use_avx512_blas3(m: usize, n: usize, k: usize, symmetric: bool) -> bool {
    has_avx512() && use_avx512_blas3_for(m, n, k, symmetric, cpuid_has_heavy_avx512_license())
}

#[inline]
#[must_use]
pub(super) fn avx512_scratch_elems(
    m: usize,
    n: usize,
    k: usize,
    par: Par,
    symmetric: bool,
) -> usize {
    avx512_scratch_elems_for(m, n, k, par, symmetric, cache_blocking_avx512())
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn loadu_pd8(src: &[f64; 8]) -> __m512d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 8]` (64 initialized bytes); `ptr` has
    // valid shared provenance and `_mm512_loadu_pd` requires no alignment; `avx512f` is enabled.
    unsafe { _mm512_loadu_pd(ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn storeu_pd8(dst: &mut [f64; 8], vals: __m512d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 8]` (64 writable bytes); `ptr` is
    // unaliased with valid mutable provenance and `_mm512_storeu_pd` requires no alignment.
    unsafe { _mm512_storeu_pd(ptr, vals) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn maskz_loadu_pd_prefix(src: &[f64], k_pre: __mmask8) -> __m512d {
    debug_assert!(!src.is_empty() && src.len() <= 8);
    debug_assert_eq!(k_pre, ((1_u16 << src.len()) - 1) as __mmask8);
    let ptr = src.as_ptr();
    // SAFETY: `k_pre` sets bits strictly at `0..src.len()`, so `_mm512_maskz_loadu_pd` reads only
    // bytes `0..src.len() * 8` within `ptr`'s live shared provenance; inactive lanes are zeroed.
    unsafe { _mm512_maskz_loadu_pd(k_pre, ptr) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn mask_storeu_pd_prefix(dst: &mut [f64], k_pre: __mmask8, vals: __m512d) {
    debug_assert!(!dst.is_empty() && dst.len() <= 8);
    debug_assert_eq!(k_pre, ((1_u16 << dst.len()) - 1) as __mmask8);
    let ptr = dst.as_mut_ptr();
    // SAFETY: `k_pre` sets bits strictly at `0..dst.len()`, so `_mm512_mask_storeu_pd` writes only
    // bytes `0..dst.len() * 8` within `ptr`'s exclusive mutable provenance; inactive lanes skip I/O.
    unsafe { _mm512_mask_storeu_pd(ptr, k_pre, vals) }
}

/// `16`-ZMM register accumulator tile representing a `16 x 8` column-major block of `f64`s.
#[derive(Clone, Copy)]
struct Acc16x8 {
    c: [(__m512d, __m512d); NR_512],
}

impl Acc16x8 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn zero() -> Self {
        let z = _mm512_setzero_pd();
        Self {
            c: [(z, z); NR_512],
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn to_cols(self) -> [[f64; MR_512]; NR_512] {
        let mut out = [[0.0_f64; MR_512]; NR_512];
        for (dst_col, &(top, bot)) in out.iter_mut().zip(self.c.iter()) {
            let (chunks, _) = dst_col.as_chunks_mut::<8>();
            storeu_pd8(&mut chunks[0], top);
            storeu_pd8(&mut chunks[1], bot);
        }
        out
    }
}

/// Rank-1 outer-product update `C_16x8 += [a0; a1] * b_8^T` (`vbroadcastsd zmm, m64`).
macro_rules! rank1_step_16x8 {
    ($a0:expr, $a1:expr, $b:expr;
     $l0:expr, $h0:expr, $l1:expr, $h1:expr, $l2:expr, $h2:expr, $l3:expr, $h3:expr,
     $l4:expr, $h4:expr, $l5:expr, $h5:expr, $l6:expr, $h6:expr, $l7:expr, $h7:expr) => {{
        let b = &$b;
        let (mut e, mut o) = (_mm512_set1_pd(b[0]), _mm512_set1_pd(b[1]));
        macro_rules! pr {
            ($p0:expr, $p1:expr, $q0:expr, $q1:expr, $re:expr, $ro:expr) => {{
                $p0 = _mm512_fmadd_pd($a0, e, $p0);
                $p1 = _mm512_fmadd_pd($a1, e, $p1);
                $re;
                $q0 = _mm512_fmadd_pd($a0, o, $q0);
                $q1 = _mm512_fmadd_pd($a1, o, $q1);
                $ro;
            }};
        }
        pr!($l0, $h0, $l1, $h1, e = _mm512_set1_pd(b[2]), o = _mm512_set1_pd(b[3]));
        pr!($l2, $h2, $l3, $h3, e = _mm512_set1_pd(b[4]), o = _mm512_set1_pd(b[5]));
        pr!($l4, $h4, $l5, $h5, e = _mm512_set1_pd(b[6]), o = _mm512_set1_pd(b[7]));
        pr!($l6, $h6, $l7, $h7, {}, {});
    }};
    ($acc:ident, $a0:expr, $a1:expr, $b:expr) => {
        rank1_step_16x8!(
            $a0, $a1, $b;
            $acc.c[0].0, $acc.c[0].1, $acc.c[1].0, $acc.c[1].1,
            $acc.c[2].0, $acc.c[2].1, $acc.c[3].0, $acc.c[3].1,
            $acc.c[4].0, $acc.c[4].1, $acc.c[5].0, $acc.c[5].1,
            $acc.c[6].0, $acc.c[6].1, $acc.c[7].0, $acc.c[7].1
        )
    };
}

/// Shared `4`-unrolled `K`-loop over packed `16 x 8` chunks invoking `$step!(a0, a1, b_row)`.
macro_rules! k_loop_16x8 {
    ($pa:expr, $pb:expr, $step:ident) => {{
        let ((a4s, a_tail), (b4s, b_tail)) = ($pa.as_chunks::<4>(), $pb.as_chunks::<4>());
        for (ap, bp) in a4s.iter().zip(b4s) {
            let (ac0, ac1) = (ap[0].as_chunks::<8>().0, ap[1].as_chunks::<8>().0);
            let (mut a0_e, mut a1_e) = (loadu_pd8(&ac0[0]), loadu_pd8(&ac0[1]));
            let (mut a0_o, mut a1_o) = (loadu_pd8(&ac1[0]), loadu_pd8(&ac1[1]));
            $step!(a0_e, a1_e, bp[0]);
            let ac2 = ap[2].as_chunks::<8>().0;
            (a0_e, a1_e) = (loadu_pd8(&ac2[0]), loadu_pd8(&ac2[1]));
            $step!(a0_o, a1_o, bp[1]);
            let ac3 = ap[3].as_chunks::<8>().0;
            (a0_o, a1_o) = (loadu_pd8(&ac3[0]), loadu_pd8(&ac3[1]));
            $step!(a0_e, a1_e, bp[2]);
            $step!(a0_o, a1_o, bp[3]);
        }
        let ((a2s, a1s), (b2s, b1s)) = (a_tail.as_chunks::<2>(), b_tail.as_chunks::<2>());
        if let ([ap], [bp]) = (a2s, b2s) {
            let (ac0, ac1) = (ap[0].as_chunks::<8>().0, ap[1].as_chunks::<8>().0);
            $step!(loadu_pd8(&ac0[0]), loadu_pd8(&ac0[1]), bp[0]);
            $step!(loadu_pd8(&ac1[0]), loadu_pd8(&ac1[1]), bp[1]);
        }
        if let ([al], [bl]) = (a1s, b1s) {
            let ac = al.as_chunks::<8>().0;
            $step!(loadu_pd8(&ac[0]), loadu_pd8(&ac[1]), *bl);
        }
    }};
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accumulate_16x8_packed_range(mut acc: Acc16x8, pa: &[f64], pb: &[f64]) -> Acc16x8 {
    macro_rules! step {
        ($a0:expr, $a1:expr, $b:expr) => {
            rank1_step_16x8!(acc, $a0, $a1, $b)
        };
    }
    k_loop_16x8!(pa.as_chunks::<MR_512>().0, pb.as_chunks::<NR_512>().0, step);
    acc
}

/// Outlined `16`-ZMM interior `16 x 8` strip kernel with unbroken `4`-unrolled `K`-loop and
/// conflict-free L2 (`_MM_HINT_T1`) prefetching across all full tiles of an `(mc, jr)` strip.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn strip_packed_16x8_avx512(
    mut cols8: [&mut [[f64; MR_512]]; NR_512],
    (alpha, eff): (f64, f64),
    kc: usize,
    pa: &[[f64; MR_512]],
    pb: &[[f64; NR_512]],
) {
    use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
    let (tiles, vecs, pb_k) = (
        cols8[0].len(),
        (_mm512_set1_pd(alpha), _mm512_set1_pd(eff)),
        &pb[..kc],
    );
    for t in 0..tiles {
        let pt = if eff != 0.0 {
            Some(t)
        } else {
            (t + 1 < tiles).then_some(t + 1)
        };
        if kc >= 64
            && let Some(pt) = pt
        {
            for col in &cols8 {
                let p0 = col[pt].as_ptr();
                #[allow(unused_unsafe, reason = "_mm_prefetch is unsafe on MSRV 1.89")]
                // SAFETY: `p0` points to a live `16`-`f64` destination tile; hint only.
                unsafe {
                    _mm_prefetch::<_MM_HINT_T1>(p0.cast())
                };
                let p1 = p0.wrapping_add(8);
                #[allow(unused_unsafe, reason = "_mm_prefetch is unsafe on MSRV 1.89")]
                // SAFETY: `p1` points 64 bytes past `p0` (second cache line of live tile).
                unsafe {
                    _mm_prefetch::<_MM_HINT_T1>(p1.cast())
                };
            }
        }
        let z = _mm512_setzero_pd();
        let (mut c00, mut c10, mut c01, mut c11) = (z, z, z, z);
        let (mut c02, mut c12, mut c03, mut c13) = (z, z, z, z);
        let (mut c04, mut c14, mut c05, mut c15) = (z, z, z, z);
        let (mut c06, mut c16, mut c07, mut c17) = (z, z, z, z);
        macro_rules! step16x8 {
            ($a0:expr, $a1:expr, $b:expr) => {
                rank1_step_16x8!(
                    $a0, $a1, $b;
                    c00, c10, c01, c11, c02, c12, c03, c13, c04, c14, c05, c15, c06, c16, c07, c17
                )
            };
        }
        k_loop_16x8!(pa[t * kc..(t + 1) * kc], pb_k, step16x8);
        let res = [
            (c00, c10),
            (c01, c11),
            (c02, c12),
            (c03, c13),
            (c04, c14),
            (c05, c15),
            (c06, c16),
            (c07, c17),
        ];
        for (col, (top, bot)) in cols8.iter_mut().zip(res) {
            let ch = col[t].as_chunks_mut::<8>().0;
            commit_vec8_avx512(&mut ch[0], top, vecs, (alpha, eff));
            commit_vec8_avx512(&mut ch[1], bot, vecs, (alpha, eff));
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accumulate_16x_w<const W: usize>(mut acc: Acc16x8, pa: &[f64], pb: &[f64]) -> Acc16x8 {
    for (al, bl) in pa
        .as_chunks::<MR_512>()
        .0
        .iter()
        .zip(pb.as_chunks::<NR_512>().0)
    {
        let ac = al.as_chunks::<8>().0;
        let (a0, a1) = (loadu_pd8(&ac[0]), loadu_pd8(&ac[1]));
        for (acc_col, &b_val) in acc.c[..W].iter_mut().zip(&bl[..W]) {
            let bv = _mm512_set1_pd(b_val);
            acc_col.0 = _mm512_fmadd_pd(a0, bv, acc_col.0);
            acc_col.1 = _mm512_fmadd_pd(a1, bv, acc_col.1);
        }
    }
    acc
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accumulate_16x_nr(acc: Acc16x8, pa: &[f64], pb: &[f64], nr_tile: usize) -> Acc16x8 {
    match nr_tile {
        8 => accumulate_16x8_packed_range(acc, pa, pb),
        7 => accumulate_16x_w::<7>(acc, pa, pb),
        6 => accumulate_16x_w::<6>(acc, pa, pb),
        5 => accumulate_16x_w::<5>(acc, pa, pb),
        4 => accumulate_16x_w::<4>(acc, pa, pb),
        3 => accumulate_16x_w::<3>(acc, pa, pb),
        2 => accumulate_16x_w::<2>(acc, pa, pb),
        1 => accumulate_16x_w::<1>(acc, pa, pb),
        _ => acc,
    }
}

/// `4 + 4` staged in-register `8 x 8` transpose halving simultaneous `4 KiB`-aliased load streams.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn transpose8x8_from(mut load: impl FnMut(usize) -> __m512d) -> [__m512d; 8] {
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
fn commit_vec8_avx512(
    dst: &mut [f64; 8],
    vals: __m512d,
    (alpha_v, eff_v): (__m512d, __m512d),
    (alpha, eff): (f64, f64),
) {
    let res = if eff == 0.0 && alpha == 1.0 {
        vals
    } else if eff == 0.0 {
        _mm512_mul_pd(alpha_v, vals)
    } else if eff == 1.0 {
        _mm512_fmadd_pd(alpha_v, vals, loadu_pd8(dst))
    } else {
        _mm512_fmadd_pd(alpha_v, vals, _mm512_mul_pd(eff_v, loadu_pd8(dst)))
    };
    storeu_pd8(dst, res);
}

/// Strict-provenance-safe masked commit of lanes `s0..s0 + len` (`1 <= len <= 8`) into `dst[..len]`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_half_subrange_avx512(
    dst: &mut [f64],
    v: __m512d,
    (s0, len): (usize, usize),
    vecs: (__m512d, __m512d),
    (alpha, eff): (f64, f64),
) {
    debug_assert!(len >= 1 && s0 + len <= 8 && dst.len() == len);
    if len == 8 {
        commit_vec8_avx512(&mut dst.as_chunks_mut::<8>().0[0], v, vecs, (alpha, eff));
        return;
    }
    let aligned = if s0 == 0 {
        v
    } else {
        let base = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
        let idx = _mm512_and_si512(
            _mm512_add_epi64(base, _mm512_set1_epi64(s0 as i64)),
            _mm512_set1_epi64(7),
        );
        _mm512_permutexvar_pd(idx, v)
    };
    let k_pre = ((1_u16 << len) - 1) as __mmask8;
    let out_v = if eff == 0.0 && alpha == 1.0 {
        aligned
    } else if eff == 0.0 {
        _mm512_mul_pd(vecs.0, aligned)
    } else if eff == 1.0 {
        _mm512_fmadd_pd(vecs.0, aligned, maskz_loadu_pd_prefix(dst, k_pre))
    } else {
        _mm512_fmadd_pd(
            vecs.0,
            aligned,
            _mm512_mul_pd(vecs.1, maskz_loadu_pd_prefix(dst, k_pre)),
        )
    };
    mask_storeu_pd_prefix(dst, k_pre, out_v);
}

/// Outlined slow epilogue for edge, row-major, strided, and diagonal tiles so `Acc16x8::to_cols()`
/// (`1 KiB` stack buffer) never inflates hot loop frames.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_tile_mode_16x8_slow<const MODE: u8>(
    c: &mut MatMut<'_, f64>,
    [i0, j0, ro, co, mr, nr]: [usize; 6],
    acc: Acc16x8,
    (alpha, beta, first_k): (f64, f64, bool),
) {
    let (gi0, gj0, eff) = (ro + i0, co + j0, if first_k { beta } else { 1.0 });
    let (vecs, ab) = ((_mm512_set1_pd(alpha), _mm512_set1_pd(eff)), (alpha, eff));
    let full = MODE == TRI_NONE || tile_is_full_rect::<MODE>(gi0, gj0, mr, nr);
    if full
        && mr == MR_512
        && nr == NR_512
        && c.is_row_major()
        && i0 + MR_512 <= c.nrows()
        && j0 + NR_512 <= c.ncols()
        && [
            (0_usize, transpose8x8_from(|i| acc.c[i].0)),
            (8_usize, transpose8x8_from(|i| acc.c[i].1)),
        ]
        .into_iter()
        .all(|(off, rows_v)| {
            c.row_slices_8_mut(i0 + off, j0, NR_512)
                .is_some_and(|rows8| {
                    for (rs, &rv) in rows8.into_iter().zip(&rows_v) {
                        commit_vec8_avx512(&mut rs.as_chunks_mut::<8>().0[0], rv, vecs, ab);
                    }
                    true
                })
        })
    {
        return;
    }
    let bounds = |dj| {
        if full {
            (0, mr)
        } else {
            active_col_rows::<MODE>(gi0, gj0 + dj, mr)
        }
    };
    if c.is_col_major()
        && (c.row_stride() == 1 || mr == 1)
        && acc.c.iter().enumerate().take(nr).all(|(dj, &(top, bot))| {
            let (r0, r1) = bounds(dj);
            r0 >= r1
                || c.col_slice_mut(i0 + r0, j0 + dj, r1 - r0)
                    .is_some_and(|cs| {
                        let tlen = if r0 < 8 { r1.min(8) - r0 } else { 0 };
                        if tlen > 0 {
                            commit_half_subrange_avx512(&mut cs[..tlen], top, (r0, tlen), vecs, ab);
                        }
                        if r1 > 8 {
                            let b0 = r0.saturating_sub(8);
                            commit_half_subrange_avx512(
                                &mut cs[tlen..],
                                bot,
                                (b0, r1 - 8 - b0),
                                vecs,
                                ab,
                            );
                        }
                        true
                    })
        })
    {
        return;
    }
    for (dj, col_vals) in acc.to_cols().iter().enumerate().take(nr) {
        let (r0, r1) = bounds(dj);
        for (di, &val) in col_vals.iter().enumerate().take(r1).skip(r0) {
            let slot = &mut c[(i0 + di, j0 + dj)];
            *slot = if first_k && beta == 0.0 {
                alpha * val
            } else if first_k && beta != 1.0 {
                alpha.mul_add(val, beta * *slot)
            } else {
                alpha.mul_add(val, *slot)
            };
        }
    }
}

/// Commit a `16 x 8` AVX-512 tile into `c` across rectangular, lower, and upper modes.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn commit_tile_mode_16x8<const MODE: u8>(
    c: &mut MatMut<'_, f64>,
    coords: [usize; 6],
    acc: Acc16x8,
    abf: (f64, f64, bool),
) {
    let ([i0, j0, ro, co, mr, nr], (alpha, beta, first_k)) = (coords, abf);
    let eff = if first_k { beta } else { 1.0 };
    let full = MODE == TRI_NONE || tile_is_full_rect::<MODE>(ro + i0, co + j0, mr, nr);
    if full
        && mr == MR_512
        && nr == NR_512
        && with_col_slices_8_mut(c, i0, j0, MR_512, |cols8| {
            let vecs = (_mm512_set1_pd(alpha), _mm512_set1_pd(eff));
            for (col_s, &(top, bot)) in cols8.into_iter().zip(acc.c.iter()) {
                let ch = col_s.as_chunks_mut::<8>().0;
                commit_vec8_avx512(&mut ch[0], top, vecs, (alpha, eff));
                commit_vec8_avx512(&mut ch[1], bot, vecs, (alpha, eff));
            }
        })
        .is_some()
    {
        return;
    }
    commit_tile_mode_16x8_slow::<MODE>(c, coords, acc, abf);
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn cert_packed_ordinary(flag: __m512i, packed: &[f64]) -> bool {
    let m = _mm512_and_si512(flag, _mm512_set1_epi64(0x600_i64 << 52));
    _mm512_cmpeq_epi64_mask(m, _mm512_setzero_si512()) == 0xFF
        || try_ordinary_slice_avx512(packed).unwrap_or_else(|| packed.iter().all(|&v| ordinary(v)))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn accum_ord_flag(flag: __m512i, v: __m512d, neg767: __m512i) -> __m512i {
    _mm512_or_si512(flag, _mm512_add_epi64(_mm512_castpd_si512(v), neg767))
}

/// Vectorized AVX-512 `A` panel packer (`MR = 16`) with `4 + 4` staged transpose, `p_band = 8`
/// stride de-aliasing, and optional fused `CHECK` exponent certification.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn pack_a_panel_avx512<const CHECK: bool>(
    a: MatRef<'_, f64>,
    (r0, mc, k0, kc): (usize, usize, usize, usize),
    dst: &mut [f64],
) -> bool {
    let (total, step, full) = (
        packed_panel_elems::<MR_512>(mc, kc),
        MR_512 * kc,
        mc / MR_512,
    );
    let (neg767, mut flag) = (_mm512_set1_epi64(-(767_i64 << 52)), _mm512_setzero_si512());
    if let Some((data, lda)) = a.try_strided_col_major() {
        let band = if lda.saturating_mul(kc) > 16_384 {
            8
        } else {
            kc.max(1)
        };
        for p_head in (0..kc).step_by(band) {
            let p_end = (p_head + band).min(kc);
            for s in 0..full {
                let row = r0 + s * MR_512;
                let chunks = dst[s * step..(s + 1) * step].as_chunks_mut::<MR_512>().0;
                for (dp, chunk) in chunks[p_head..p_end].iter_mut().enumerate() {
                    let off = (k0 + p_head + dp) * lda + row;
                    let src = data[off..off + MR_512].as_chunks::<8>().0;
                    let (v0, v1) = (loadu_pd8(&src[0]), loadu_pd8(&src[1]));
                    if CHECK {
                        flag = accum_ord_flag(accum_ord_flag(flag, v0, neg767), v1, neg767);
                    }
                    let out = chunk.as_chunks_mut::<8>().0;
                    storeu_pd8(&mut out[0], v0);
                    storeu_pd8(&mut out[1], v1);
                }
            }
        }
    } else if let Some((data, lda)) = a.try_strided_row_major() {
        let kc8 = (kc / 8) * 8;
        for s in 0..full {
            let base = (r0 + s * MR_512) * lda + k0;
            let rows: [&[f64]; MR_512] = std::array::from_fn(|d| &data[base + d * lda..][..kc]);
            let rc: [&[[f64; 8]]; MR_512] = std::array::from_fn(|d| rows[d].as_chunks::<8>().0);
            let chunks = dst[s * step..(s + 1) * step].as_chunks_mut::<MR_512>().0;
            for (blk, out8) in chunks[..kc8].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                for half in 0..2 {
                    let t = transpose8x8_from(|d| loadu_pd8(&rc[half * 8 + d][blk]));
                    for (dst_c, &v) in out8.iter_mut().zip(&t) {
                        if CHECK {
                            flag = accum_ord_flag(flag, v, neg767);
                        }
                        storeu_pd8(&mut dst_c.as_chunks_mut::<8>().0[half], v);
                    }
                }
            }
            for (p, chunk) in chunks.iter_mut().enumerate().take(kc).skip(kc8) {
                *chunk = std::array::from_fn(|d| rows[d][p]);
                if CHECK {
                    let c8 = chunk.as_chunks::<8>().0;
                    flag = accum_ord_flag(
                        accum_ord_flag(flag, loadu_pd8(&c8[0]), neg767),
                        loadu_pd8(&c8[1]),
                        neg767,
                    );
                }
            }
        }
    } else {
        pack_a_panel_tiled::<MR_512>(a, r0, mc, k0, kc, &mut dst[..total]);
        return !CHECK || cert_packed_ordinary(_mm512_set1_epi64(0x600_i64 << 52), &dst[..total]);
    }
    if CHECK && full > 0 && !cert_packed_ordinary(flag, &dst[..full * step]) {
        return false;
    }
    let ir = full * MR_512;
    if ir < mc {
        let rem = &mut dst[full * step..total];
        pack_a_micro::<MR_512>(a, r0 + ir, mc - ir, k0, kc, rem);
        if CHECK && !cert_packed_ordinary(_mm512_set1_epi64(0x600_i64 << 52), rem) {
            return false;
        }
    }
    true
}

/// Vectorized AVX-512 `B` (or weighted `diag(w) * X`) panel packer (`NR = 8`) with `4 + 4`
/// staged transpose, `p_band = 8` stride de-aliasing, and optional fused `CHECK`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn pack_b_panel_avx512<const CHECK: bool>(
    b: MatRef<'_, f64>,
    weights: Option<&[f64]>,
    (k0, kc, c0, nc): (usize, usize, usize, usize),
    dst: &mut [f64],
) -> bool {
    let (total, step, full) = (
        packed_panel_elems::<NR_512>(nc, kc),
        NR_512 * kc,
        nc / NR_512,
    );
    let w_slice = weights.map(|w| &w[k0..k0 + kc]);
    let (neg767, mut flag) = (_mm512_set1_epi64(-(767_i64 << 52)), _mm512_setzero_si512());
    if let Some((data, ldb)) = b.try_strided_row_major() {
        let band = if ldb.saturating_mul(kc) > 16_384 {
            8
        } else {
            kc.max(1)
        };
        for p_head in (0..kc).step_by(band) {
            let p_end = (p_head + band).min(kc);
            for s in 0..full {
                let col = c0 + s * NR_512;
                let chunks = dst[s * step..(s + 1) * step].as_chunks_mut::<NR_512>().0;
                for (dp, chunk) in chunks[p_head..p_end].iter_mut().enumerate() {
                    let off = (k0 + p_head + dp) * ldb + col;
                    let mut v = loadu_pd8(&data[off..off + NR_512].as_chunks::<8>().0[0]);
                    if let Some(ws) = w_slice {
                        v = _mm512_mul_pd(_mm512_set1_pd(ws[p_head + dp]), v);
                    }
                    if CHECK {
                        flag = accum_ord_flag(flag, v, neg767);
                    }
                    storeu_pd8(chunk, v);
                }
            }
        }
    } else if let Some((data, ldb)) = b.try_strided_col_major() {
        let (kc8, w_ch) = ((kc / 8) * 8, w_slice.map(|ws| ws.as_chunks::<8>().0));
        for s in 0..full {
            let base = (c0 + s * NR_512) * ldb + k0;
            let cols: [&[f64]; NR_512] = std::array::from_fn(|d| &data[base + d * ldb..][..kc]);
            let cc: [&[[f64; 8]]; NR_512] = std::array::from_fn(|d| cols[d].as_chunks::<8>().0);
            let chunks = dst[s * step..(s + 1) * step].as_chunks_mut::<NR_512>().0;
            for (blk, out8) in chunks[..kc8].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let rows = if let Some(wc) = w_ch {
                    let wv = loadu_pd8(&wc[blk]);
                    transpose8x8_from(|d| _mm512_mul_pd(wv, loadu_pd8(&cc[d][blk])))
                } else {
                    transpose8x8_from(|d| loadu_pd8(&cc[d][blk]))
                };
                for (row_dst, &rv) in out8.iter_mut().zip(&rows) {
                    if CHECK {
                        flag = accum_ord_flag(flag, rv, neg767);
                    }
                    storeu_pd8(row_dst, rv);
                }
            }
            for (p, chunk) in chunks.iter_mut().enumerate().take(kc).skip(kc8) {
                *chunk = match w_slice {
                    Some(ws) => std::array::from_fn(|d| ws[p] * cols[d][p]),
                    None => std::array::from_fn(|d| cols[d][p]),
                };
                if CHECK {
                    flag = accum_ord_flag(flag, loadu_pd8(chunk), neg767);
                }
            }
        }
    } else {
        match weights {
            Some(w) => {
                pack_b_weighted_panel_tiled::<NR_512>(b, w, k0, kc, c0, nc, &mut dst[..total])
            }
            None => pack_b_panel_tiled::<NR_512>(b, k0, kc, c0, nc, &mut dst[..total]),
        }
        return !CHECK || cert_packed_ordinary(_mm512_set1_epi64(0x600_i64 << 52), &dst[..total]);
    }
    if CHECK && full > 0 && !cert_packed_ordinary(flag, &dst[..full * step]) {
        return false;
    }
    let jr = full * NR_512;
    if jr < nc {
        let rem = &mut dst[full * step..total];
        match weights {
            Some(w) => pack_b_weighted_micro::<NR_512>(b, w, k0, kc, c0 + jr, nc - jr, rem),
            None => pack_b_micro::<NR_512>(b, k0, kc, c0 + jr, nc - jr, rem),
        }
        if CHECK && !cert_packed_ordinary(_mm512_set1_epi64(0x600_i64 << 52), rem) {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct GemmArgs<'a>(
    f64,
    f64,
    MatRef<'a, f64>,
    MatRef<'a, f64>,
    Option<&'a [f64]>,
);

/// Small-matrix stack-micro-tiled AVX-512 kernel (`0` workspace bytes, `0`-ULP `KC` parity).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn slab_small_mode_avx512<const MODE: u8>(
    GemmArgs(alpha, beta, a, b, weights): GemmArgs<'_>,
    mut c_slab: MatMut<'_, f64>,
) {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    let (mut a_micro, mut b_micro) = ([0.0_f64; MR_512 * MICRO_KC], [0.0_f64; NR_512 * MICRO_KC]);
    let pack_b = |p, d, c0, nr, dst: &mut [f64]| match weights {
        Some(w) => pack_b_weighted_micro::<NR_512>(b, w, p, d, c0, nr, dst),
        None => pack_b_micro::<NR_512>(b, p, d, c0, nr, dst),
    };
    for p0 in (0..k).step_by(KC) {
        let (kc, first_k) = ((k - p0).min(KC), p0 == 0);
        for jr in (0..n).step_by(NR_512) {
            if MODE == TRI_LOWER && m <= jr {
                break;
            }
            let nr = (n - jr).min(NR_512);
            let (ir0, ir1) = tri_ir_bounds::<MODE, MR_512>(0, m, jr, nr);
            if kc <= MICRO_KC && ir0 < ir1 {
                pack_b(p0, kc, jr, nr, &mut b_micro[..NR_512 * kc]);
            }
            for ir in (ir0..ir1).step_by(MR_512) {
                let mr = (m - ir).min(MR_512);
                if MODE == TRI_LOWER && ir + mr <= jr {
                    continue;
                }
                let mut acc = Acc16x8::zero();
                for sp in (0..kc).step_by(MICRO_KC) {
                    let sk = (kc - sp).min(MICRO_KC);
                    let (ad, bd) = (&mut a_micro[..MR_512 * sk], &mut b_micro[..NR_512 * sk]);
                    pack_a_micro::<MR_512>(a, ir, mr, p0 + sp, sk, ad);
                    if kc > MICRO_KC {
                        pack_b(p0 + sp, sk, jr, nr, bd);
                    }
                    acc = accumulate_16x_nr(acc, ad, bd, nr);
                }
                commit_tile_mode_16x8::<MODE>(
                    &mut c_slab,
                    [ir, jr, 0, 0, mr, nr],
                    acc,
                    (alpha, beta, first_k),
                );
            }
        }
    }
}

/// Shared `jr -> ir` panel compute over packed `pack_a_mc` and `pack_b_nc`, routing interior full
/// `16 x 8` column strips to the outlined 16-ZMM kernel [`strip_packed_16x8_avx512`].
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn compute_panel_16x8<const MODE: u8>(
    c_slab: &mut MatMut<'_, f64>,
    [i0, j0, ro, co, mc, nc, kc]: [usize; 7],
    (alpha, beta, first_k): (f64, f64, bool),
    pack_a_mc: &[f64],
    pack_b_nc: &[f64],
) {
    let (gi_ic, gj_jc, eff) = (ro + i0, co + j0, if first_k { beta } else { 1.0 });
    let (a_step, b_step) = (MR_512 * kc, NR_512 * kc);
    let col_unit = c_slab.is_col_major() && c_slab.row_stride() == 1;
    let jr_start = if MODE == TRI_UPPER {
        (gi_ic.saturating_sub(gj_jc) / NR_512) * NR_512
    } else {
        0
    };
    let pa_chunks = pack_a_mc.as_chunks::<MR_512>().0;
    for jr in (jr_start..nc).step_by(NR_512) {
        let gj_jr = gj_jc + jr;
        if MODE == TRI_LOWER && gi_ic + mc <= gj_jr {
            break;
        }
        let nr = (nc - jr).min(NR_512);
        let (ir0, ir1) = tri_ir_bounds::<MODE, MR_512>(gi_ic, mc, gj_jr, nr);
        if ir0 >= ir1 {
            continue;
        }
        let pb = &pack_b_nc[(jr / NR_512) * b_step..][..b_step];
        let (rect0, rect1) = if nr == NR_512 && col_unit {
            tri_rect_bounds_16x8::<MODE>(gi_ic, gj_jr, ir0, ir1)
        } else {
            (ir0, ir0)
        };
        let run_tail = |c_s: &mut MatMut<'_, f64>, start: usize, end: usize| {
            for ir in (start..end).step_by(MR_512) {
                let mr = (mc - ir).min(MR_512);
                if MODE == TRI_LOWER && gi_ic + ir + mr <= gj_jr {
                    continue;
                }
                let pa = &pack_a_mc[(ir / MR_512) * a_step..][..a_step];
                let acc = accumulate_16x_nr(Acc16x8::zero(), pa, pb, nr);
                commit_tile_mode_16x8::<MODE>(
                    c_s,
                    [i0 + ir, j0 + jr, ro, co, mr, nr],
                    acc,
                    (alpha, beta, first_k),
                );
            }
        };
        run_tail(c_slab, ir0, rect0);
        if rect0 < rect1
            && with_col_slices_8_mut(c_slab, i0 + rect0, j0 + jr, rect1 - rect0, |cols8| {
                let pa_r = &pa_chunks[(rect0 / MR_512) * kc..(rect1 / MR_512) * kc];
                strip_packed_16x8_avx512(
                    cols8.map(|s| s.as_chunks_mut::<MR_512>().0),
                    (alpha, eff),
                    kc,
                    pa_r,
                    pb.as_chunks::<NR_512>().0,
                );
            })
            .is_none()
        {
            run_tail(c_slab, rect0, rect1);
        }
        run_tail(c_slab, rect1, ir1);
    }
}

/// Sequential BLIS cache-blocked (`NC -> KC -> MC -> NR -> MR`) AVX-512 `16 x 8` macro loop,
/// optionally fusing upfront pack+check (`CHECK_FIRST`) before the very first write to `C`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn slab_packed_avx512<const MODE: u8, const CHECK_FIRST: bool>(
    GemmArgs(alpha, beta, a, b, weights): GemmArgs<'_>,
    mut c_slab: MatMut<'_, f64>,
    scratch: &mut [f64],
) -> bool {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    let max_kc = k.min(KC);
    let (max_mc, max_nc) =
        effective_panel_caps_512(cache_blocking_avx512(), m, n, max_kc, scratch.len());
    let pa_cap = packed_panel_elems::<MR_512>(max_mc, max_kc).next_multiple_of(8);
    let pb_cap = packed_panel_elems::<NR_512>(max_nc, max_kc).next_multiple_of(8);
    if CHECK_FIRST && pa_cap + L1D_PHASE_PAD_F64 + pb_cap > scratch.len() {
        return false;
    }
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[L1D_PHASE_PAD_F64..L1D_PHASE_PAD_F64 + pb_cap];
    if CHECK_FIRST {
        let (pb0, pa0) = (
            packed_panel_elems::<NR_512>(max_nc, max_kc),
            packed_panel_elems::<MR_512>(max_mc, max_kc),
        );
        if !pack_b_panel_avx512::<true>(b, None, (0, max_kc, 0, max_nc), &mut pack_b[..pb0])
            || !pack_a_panel_avx512::<true>(a, (0, max_mc, 0, max_kc), &mut pack_a[..pa0])
            || !check_unpacked_ordinary_512::<MODE>(
                a,
                b,
                c_slab.as_ref(),
                beta,
                (max_mc, max_nc, max_kc),
            )
        {
            return false;
        }
    }
    for j0 in (0..n).step_by(max_nc.max(1)) {
        let nc = (n - j0).min(max_nc.max(1));
        if MODE == TRI_LOWER && m <= j0 {
            break;
        }
        for p0 in (0..k).step_by(KC) {
            let (kc, first_k) = ((k - p0).min(KC), p0 == 0);
            let pb_used = packed_panel_elems::<NR_512>(nc, kc);
            if !(CHECK_FIRST && j0 == 0 && p0 == 0) {
                pack_b_panel_avx512::<false>(b, weights, (p0, kc, j0, nc), &mut pack_b[..pb_used]);
            }
            for i0 in (0..m).step_by(max_mc) {
                let mc = (m - i0).min(max_mc);
                if (MODE == TRI_LOWER && i0 + mc <= j0) || (MODE == TRI_UPPER && i0 >= j0 + nc) {
                    continue;
                }
                let pa_used = packed_panel_elems::<MR_512>(mc, kc);
                if !(CHECK_FIRST && j0 == 0 && p0 == 0 && i0 == 0) {
                    pack_a_panel_avx512::<false>(a, (i0, mc, p0, kc), &mut pack_a[..pa_used]);
                }
                compute_panel_16x8::<MODE>(
                    &mut c_slab,
                    [i0, j0, 0, 0, mc, nc, kc],
                    (alpha, beta, first_k),
                    &pack_a[..pa_used],
                    &pack_b[..pb_used],
                );
            }
        }
    }
    true
}

/// Fast-extract `jb` columns of `B = A^T` directly from `shared_pack_a` (zero strided reads).
#[cfg(feature = "rayon")]
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn extract_b_from_shared_a(
    shared_a: &[f64],
    rel_start: usize,
    jb: usize,
    kc: usize,
    dst: &mut [f64],
) {
    let (a_step, b_step) = (MR_512 * kc, NR_512 * kc);
    for q in 0..jb.div_ceil(NR_512) {
        let (rel_col, nr) = (rel_start + q * NR_512, (jb - q * NR_512).min(NR_512));
        let (a_strip, half_off) = (rel_col / MR_512, ((rel_col / NR_512) & 1) * NR_512);
        let a_ch = shared_a[a_strip * a_step..(a_strip + 1) * a_step]
            .as_chunks::<MR_512>()
            .0;
        let b_ch = dst[q * b_step..(q + 1) * b_step]
            .as_chunks_mut::<NR_512>()
            .0;
        for (ac, bc) in a_ch.iter().zip(b_ch.iter_mut()) {
            if nr == NR_512 {
                storeu_pd8(
                    bc,
                    loadu_pd8(&ac[half_off..half_off + NR_512].as_chunks::<8>().0[0]),
                );
            } else {
                bc[..nr].copy_from_slice(&ac[half_off..half_off + nr]);
                bc[nr..].fill(0.0);
            }
        }
    }
}

/// Unified `compute_col_task` (`SPLIT_COLS = true`) / `compute_row_task` (`SPLIT_COLS = false`)
/// parallel BLIS task kernel with SYRK `shared_pack_a -> local_b` fast extraction.
#[cfg(feature = "rayon")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn compute_shared_task_avx512<const MODE: u8, const SPLIT_COLS: bool>(
    GemmArgs(alpha, beta, a, b, weights): GemmArgs<'_>,
    (inner_cap, worker_cap, syrk_same_a): (usize, usize, bool),
    (p0, kc, first_k): (usize, usize, bool),
    (s_blk, s_len): (usize, usize),
    (t_off, c_task): (usize, &mut MatMut<'_, f64>),
    shared_p: &[f64],
    local_p: &mut [f64],
) {
    let task_len = if SPLIT_COLS {
        c_task.ncols()
    } else {
        c_task.nrows()
    };
    let skip_tri = |r0: usize, mr: usize, c0: usize, nc: usize| {
        (MODE == TRI_LOWER && r0 + mr <= c0) || (MODE == TRI_UPPER && r0 >= c0 + nc)
    };
    let (r_all, c_all) = if SPLIT_COLS {
        ((s_blk, s_len), (t_off, task_len))
    } else {
        ((t_off, task_len), (s_blk, s_len))
    };
    if skip_tri(r_all.0, r_all.1, c_all.0, c_all.1) {
        return;
    }
    let s_step = if SPLIT_COLS { MR_512 * kc } else { NR_512 * kc };
    for t_sub in (0..task_len).step_by(worker_cap.max(1)) {
        let (tb, gt) = ((task_len - t_sub).min(worker_cap.max(1)), t_off + t_sub);
        let (r_t, c_t) = if SPLIT_COLS {
            ((s_blk, s_len), (gt, tb))
        } else {
            ((gt, tb), (s_blk, s_len))
        };
        if skip_tri(r_t.0, r_t.1, c_t.0, c_t.1) {
            continue;
        }
        let loc_used = if SPLIT_COLS {
            packed_panel_elems::<NR_512>(tb, kc)
        } else {
            packed_panel_elems::<MR_512>(tb, kc)
        };
        if SPLIT_COLS {
            if syrk_same_a
                && weights.is_none()
                && gt >= s_blk
                && gt + tb <= s_blk + s_len
                && (gt - s_blk).is_multiple_of(NR_512)
            {
                extract_b_from_shared_a(shared_p, gt - s_blk, tb, kc, &mut local_p[..loc_used]);
            } else {
                pack_b_panel_avx512::<false>(
                    b,
                    weights,
                    (p0, kc, gt, tb),
                    &mut local_p[..loc_used],
                );
            }
        } else {
            pack_a_panel_avx512::<false>(a, (gt, tb, p0, kc), &mut local_p[..loc_used]);
        }
        for s_sub in (0..s_len).step_by(inner_cap) {
            let (sb, gs) = ((s_len - s_sub).min(inner_cap), s_blk + s_sub);
            let ((r0, mr), (c0, nc)) = if SPLIT_COLS {
                ((gs, sb), (gt, tb))
            } else {
                ((gt, tb), (gs, sb))
            };
            if skip_tri(r0, mr, c0, nc) {
                continue;
            }
            if SPLIT_COLS {
                let (a_off, pa) = (
                    (s_sub / MR_512) * s_step,
                    packed_panel_elems::<MR_512>(sb, kc),
                );
                compute_panel_16x8::<MODE>(
                    c_task,
                    [gs, t_sub, 0, t_off, sb, tb, kc],
                    (alpha, beta, first_k),
                    &shared_p[a_off..a_off + pa],
                    &local_p[..loc_used],
                );
            } else {
                let (b_off, pb) = (
                    (s_sub / NR_512) * s_step,
                    packed_panel_elems::<NR_512>(sb, kc),
                );
                compute_panel_16x8::<MODE>(
                    c_task,
                    [t_sub, gs, t_off, 0, tb, sb, kc],
                    (alpha, beta, first_k),
                    &local_p[..loc_used],
                    &shared_p[b_off..b_off + pb],
                );
            }
        }
    }
}

#[cfg(feature = "rayon")]
fn run_shared_mode_avx512<const MODE: u8, const SPLIT_COLS: bool>(
    args: GemmArgs<'_>,
    c: MatMut<'_, f64>,
    (mc_cap, nc_cap, workers, syrk_same_a): (usize, usize, usize, bool),
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    let (m, n, k) = (c.nrows(), c.ncols(), args.2.ncols());
    let (_, w_cap, _, _, _, total) = if SPLIT_COLS {
        par_shared_col_layout_512(m, n, k, mc_cap, nc_cap, workers)
    } else {
        par_shared_row_layout_512(m, n, k, mc_cap, nc_cap, workers)
    };
    let inner_cap = if SPLIT_COLS { mc_cap } else { nc_cap };
    let (scratch, _) = ws.packing_frame(total)?.try_alloc::<f64>(total)?;
    run_shared_par_16x8::<MODE, SPLIT_COLS>(
        c,
        k,
        (mc_cap, nc_cap),
        par,
        workers,
        scratch,
        |p0, kc, s0, s_len, dst| {
            if SPLIT_COLS {
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
                unsafe { pack_a_panel_avx512::<false>(args.2, (s0, s_len, p0, kc), dst) };
            } else {
                // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
                unsafe { pack_b_panel_avx512::<false>(args.3, args.4, (p0, kc, s0, s_len), dst) };
            }
        },
        |pk, blk, task, sp, lp| {
            // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
            unsafe {
                compute_shared_task_avx512::<MODE, SPLIT_COLS>(
                    args,
                    (inner_cap, w_cap, syrk_same_a),
                    pk,
                    blk,
                    task,
                    sp,
                    lp,
                );
            }
        },
    )
}

/// Shared sequential/parallel driver executing `slab_small_mode_avx512`, sequential BLIS, or the
/// 2-phase shared-panel parallel `16 x 8` BLIS engine.
fn run_mode_avx512<const MODE: u8>(
    args: GemmArgs<'_>,
    c: MatMut<'_, f64>,
    (orig_m, orig_n, symmetric, use_small, syrk_same_a): (usize, usize, bool, bool, bool),
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    if c.is_empty() {
        return Ok(());
    }
    let k = args.2.ncols();
    if k == 0 || args.0 == 0.0 {
        scale_or_zero_mode::<MODE>(c, 0, 0, args.1);
        return Ok(());
    }
    if use_small {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
        unsafe { slab_small_mode_avx512::<MODE>(args, c) };
        return Ok(());
    }
    let (mc_cap, nc_cap) = cache_blocking_avx512();
    #[cfg(feature = "rayon")]
    {
        let (split_cols, workers) = resolve_avx512_workers(&c, orig_m, orig_n, k, symmetric, par);
        if workers > 1 {
            return if split_cols {
                run_shared_mode_avx512::<MODE, true>(
                    args,
                    c,
                    (mc_cap, nc_cap, workers, syrk_same_a),
                    par,
                    ws,
                )
            } else {
                run_shared_mode_avx512::<MODE, false>(
                    args,
                    c,
                    (mc_cap, nc_cap, workers, false),
                    par,
                    ws,
                )
            };
        }
    }
    #[cfg(not(feature = "rayon"))]
    let _ = (par, symmetric, syrk_same_a);

    let seq_elems = seq_scratch_elems_512(mc_cap, nc_cap, orig_m, orig_n, k);
    let (scratch, _) = ws.packing_frame(seq_elems)?.try_alloc::<f64>(seq_elems)?;
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA at dispatch.
    unsafe { slab_packed_avx512::<MODE, false>(args, c, scratch) };
    Ok(())
}

fn try_fused_checked_impl<const MODE: u8>(
    (beta, alpha): (f64, f64),
    c: &mut MatMut<'_, f64>,
    (a, b): (MatRef<'_, f64>, MatRef<'_, f64>),
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    let (m, n, k, sym) = (c.nrows(), c.ncols(), a.ncols(), MODE != TRI_NONE);
    if !has_avx512()
        || m == 0
        || n == 0
        || k == 0
        || alpha == 0.0
        || !ordinary(alpha)
        || (beta != 0.0 && !ordinary(beta))
        || (sym && is_small_symmetric(n, k))
        || (!sym && is_small_gemm(m, n, k))
    {
        return false;
    }
    let flip = !c.is_col_major() && c.is_row_major();
    let (cv, a, b) = if flip {
        (
            c.reborrow_mut().transpose_mut(),
            b.transpose(),
            a.transpose(),
        )
    } else {
        (c.reborrow_mut(), a, b)
    };
    #[cfg(feature = "rayon")]
    if resolve_avx512_workers(&cv, m, n, k, sym, par).1 > 1 {
        return false;
    }
    #[cfg(not(feature = "rayon"))]
    let _ = par;

    let (mc_cap, nc_cap) = cache_blocking_avx512();
    let needed = seq_scratch_elems_512(mc_cap, nc_cap, m, n, k);
    let Ok(frame) = ws.packing_frame(needed) else {
        return false;
    };
    let Ok((scratch, _)) = frame.try_alloc::<f64>(needed) else {
        return false;
    };
    let args = GemmArgs(alpha, beta, a, b, None);
    match (MODE, flip) {
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA above.
        (TRI_NONE, _) => unsafe { slab_packed_avx512::<TRI_NONE, true>(args, cv, scratch) },
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA above.
        (TRI_LOWER, false) | (TRI_UPPER, true) => unsafe {
            slab_packed_avx512::<TRI_LOWER, true>(args, cv, scratch)
        },
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA above.
        _ => unsafe { slab_packed_avx512::<TRI_UPPER, true>(args, cv, scratch) },
    }
}

/// Fused sequential pack+check+compute GEMM on `x86_64` AVX-512 (zero upfront scan on `1T`).
pub(super) fn try_gemm_fused_checked_avx512(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    try_fused_checked_impl::<TRI_NONE>((beta, alpha), c, (a, b), par, ws)
}

/// Fused sequential pack+check+compute triangular GEMMT on `x86_64` AVX-512.
pub(super) fn try_gemmt_fused_checked_avx512<const LOWER: bool>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    if LOWER {
        try_fused_checked_impl::<TRI_LOWER>((beta, alpha), c, (a, b), par, ws)
    } else {
        try_fused_checked_impl::<TRI_UPPER>((beta, alpha), c, (a, b), par, ws)
    }
}

/// Dispatch entry for `gemm_dispatch` / `gemm_dispatch_with_frame` on `x86_64` AVX-512.
pub(super) fn gemm_avx512(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    debug_assert!(has_avx512());
    let (m, n, k) = (c.nrows(), c.ncols(), a.ncols());
    let (c, a, b) = if !c.is_col_major() && c.is_row_major() {
        (c.transpose_mut(), b.transpose(), a.transpose())
    } else {
        (c, a, b)
    };
    run_mode_avx512::<TRI_NONE>(
        GemmArgs(alpha, beta, a, b, None),
        c,
        (m, n, false, is_small_gemm(m, n, k), false),
        par,
        ws,
    )
}

/// Dispatch entry for native BLIS triangular `gemmt` on `x86_64` AVX-512.
pub(super) fn gemmt_avx512_with_frame<const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    debug_assert!(has_avx512());
    let (n, k) = (c.nrows(), a.ncols());
    let (c, a, b, lower) = if !c.is_col_major() && c.is_row_major() {
        (c.transpose_mut(), b.transpose(), a.transpose(), !LOWER)
    } else {
        (c, a, b, LOWER)
    };
    let (args, cfg) = (
        GemmArgs(alpha, beta, a, b, None),
        (n, n, true, is_small_symmetric(n, k), false),
    );
    if lower {
        run_mode_avx512::<TRI_LOWER>(args, c, cfg, par, &mut frame)
    } else {
        run_mode_avx512::<TRI_UPPER>(args, c, cfg, par, &mut frame)
    }
}

/// Dispatch entry for `syrk` (`mirror_upper = true`) and `syrk_lower` (`mirror_upper = false`).
pub(super) fn syrk_avx512(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    mirror_upper: bool,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    debug_assert!(has_avx512());
    let (n, k) = (c.nrows(), a.ncols());
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_symmetric(c, beta, mirror_upper);
        return Ok(());
    }
    let mut c_work = if mirror_upper && beta == 0.0 && c.try_as_row_major_slice_mut().is_some() {
        c.reborrow_mut().transpose_mut()
    } else {
        c.reborrow_mut()
    };
    let cfg = (n, n, true, is_small_symmetric(n, k), true);
    run_mode_avx512::<TRI_LOWER>(
        GemmArgs(alpha, beta, a, a.transpose(), None),
        c_work.reborrow_mut(),
        cfg,
        par,
        ws,
    )?;
    if mirror_upper {
        #[cfg(feature = "rayon")]
        mirror_columns_par(&mut c_work, par, resolve_lower_slabs(n, k, par, n));
        #[cfg(not(feature = "rayon"))]
        mirror_lower_to_upper(&mut c_work);
    }
    Ok(())
}

pub(super) fn syr2k_lower_avx512(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx512());
    let (n, k) = (c.nrows(), a.ncols());
    let cfg = (n, n, true, is_small_symmetric(n, k), false);
    run_mode_avx512::<TRI_LOWER>(
        GemmArgs(alpha, beta, a, b.transpose(), None),
        c.reborrow_mut(),
        cfg,
        par,
        ws,
    )?;
    if k == 0 || alpha == 0.0 {
        return Ok(());
    }
    run_mode_avx512::<TRI_LOWER>(
        GemmArgs(alpha, 1.0, b, a.transpose(), None),
        c,
        cfg,
        par,
        ws,
    )
}

pub(super) fn gram_xtwx_avx512(
    mut out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    debug_assert!(has_avx512());
    let (p, n) = (out.nrows(), x.nrows());
    if p == 0 {
        return Ok(());
    }
    if n == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let cfg = (p, p, true, is_small_symmetric(p, n), false);
    run_mode_avx512::<TRI_LOWER>(
        GemmArgs(1.0, 0.0, x.transpose(), x, Some(weights)),
        out.reborrow_mut(),
        cfg,
        par,
        ws,
    )?;
    mirror_lower_to_upper(&mut out);
    Ok(())
}

/// Right-side transposed lower triangular panel solver ($X L^\top = B$, `b.ncols() <= 64`) using
/// `16 x 8` AVX-512 tiles (`RIGHT_PANEL_LEAF = 48 = 3 x 16 = 6 x 8`), returning `(rows, cols)`.
pub(super) fn trsm_panel_avx512(l: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    if b.nrows() < MR_512
        || b.ncols() < NR_512
        || !b.is_col_major()
        || b.ncols() > super::TRSM_PANEL_MAX
        || !has_avx512()
    {
        return Ok((0, 0));
    }
    // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA support above. Checked matrix splits
    // separate prior columns from each exclusive output tile; all loads/stores use bounded arrays.
    unsafe { trsm_panel_avx512_inner(l, b) }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
fn trsm_panel_avx512_inner(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    let (full, rows) = ((b.ncols() / NR_512) * NR_512, (b.nrows() / MR_512) * MR_512);
    let mut coeffs = [[0.0_f64; NR_512]; super::TRSM_PANEL_MAX];

    for j in (0..full).step_by(NR_512) {
        for (p, line) in coeffs[..j + NR_512].iter_mut().enumerate() {
            for (r, slot) in line.iter_mut().enumerate().skip(p.saturating_sub(j)) {
                *slot = -l[(j + r, p)];
            }
        }
        let (prior, mut rhs) = b.reborrow_mut().split_at_col_mut(j)?;
        let (ld, x) = (prior.col_stride(), prior.as_ref().as_storage_slice());

        for i in (0..rows).step_by(MR_512) {
            let solved = with_col_slices_8_mut(&mut rhs, i, 0, MR_512, |cols| {
                let mut acc = Acc16x8::zero();
                for (c, col_s) in cols.iter().enumerate() {
                    let ch = col_s.as_chunks::<8>().0;
                    acc.c[c] = (loadu_pd8(&ch[0]), loadu_pd8(&ch[1]));
                }
                for (p, line) in coeffs[..j].iter().enumerate() {
                    let ac = x[i + p * ld..i + p * ld + MR_512].as_chunks::<8>().0;
                    rank1_step_16x8!(acc, loadu_pd8(&ac[0]), loadu_pd8(&ac[1]), *line);
                }
                for c in 0..NR_512 {
                    let row = &coeffs[j + c];
                    let d = _mm512_set1_pd(-row[c]);
                    let (lo, hi) = (_mm512_div_pd(acc.c[c].0, d), _mm512_div_pd(acc.c[c].1, d));
                    let ch = cols[c].as_chunks_mut::<8>().0;
                    storeu_pd8(&mut ch[0], lo);
                    storeu_pd8(&mut ch[1], hi);
                    for (acc_r, &coeff) in acc.c[c + 1..].iter_mut().zip(&row[c + 1..]) {
                        let t = _mm512_set1_pd(coeff);
                        acc_r.0 = _mm512_fmadd_pd(lo, t, acc_r.0);
                        acc_r.1 = _mm512_fmadd_pd(hi, t, acc_r.1);
                    }
                }
            });
            if solved.is_none() {
                return Err(linearspan_core::Error::InvalidInput {
                    detail: "expected eight contiguous TRSM column strips".to_owned(),
                });
            }
        }
    }
    Ok((rows, full))
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatRef, Par, Workspace};

    use super::{
        KC, L1D_PHASE_PAD_F64, MR_512, NR_512, avx512_scratch_elems, cache_blocking_avx512,
        commit_half_subrange_avx512, cpuid_has_heavy_avx512_license, gemm_avx512,
        gemmt_avx512_with_frame, gram_xtwx_avx512, has_avx512, loadu_pd8, packed_panel_elems,
        seq_scratch_elems_512, storeu_pd8, syr2k_lower_avx512, syrk_avx512, transpose8x8_from,
        trsm_panel_avx512, try_gemm_fused_checked_avx512, try_gemmt_fused_checked_avx512,
        use_avx512_blas3, use_avx512_blas3_for,
    };
    use crate::blas3::{
        gemm_scalar_into, gram_xtwx_scalar_into, syr2k_lower_scalar_into, syrk_lower_scalar_into,
        syrk_scalar_into,
    };

    fn make_mat(rows: usize, cols: usize, row_major: bool, seed: usize) -> Mat<f64> {
        let m = Mat::from_fn(rows, cols, |i, j| {
            let v = ((i.wrapping_mul(13) ^ j.wrapping_mul(29) ^ seed.wrapping_mul(7)) % 41) as f64;
            (v - 20.0) * 0.125
        });
        if row_major { m.to_row_major() } else { m }
    }

    fn assert_bitwise_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, ctx: &str) {
        assert_eq!(got.shape(), want.shape(), "{ctx}: shape mismatch");
        for j in 0..got.ncols() {
            for i in 0..got.nrows() {
                assert_eq!(
                    got[(i, j)].to_bits(),
                    want[(i, j)].to_bits(),
                    "{ctx} at ({i},{j}): got={} want={}",
                    got[(i, j)],
                    want[(i, j)]
                );
            }
        }
    }

    fn assert_bitwise_symmetric(m: MatRef<'_, f64>, ctx: &str) {
        assert_eq!(m.nrows(), m.ncols(), "{ctx}: non-square");
        for j in 0..m.ncols() {
            for i in (j + 1)..m.nrows() {
                assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "{ctx}: asymmetry at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn avx512_blocking_crossover_and_scratch_invariants() {
        let (mc, nc) = cache_blocking_avx512();
        assert_eq!(mc % MR_512, 0);
        assert_eq!(nc % NR_512, 0);
        assert!(mc <= nc);
        #[cfg(not(miri))]
        {
            assert!((64..=128).contains(&mc));
            assert_eq!(mc % 32, 0);
            assert!((384..=1536).contains(&nc));
        }
        let _ = cpuid_has_heavy_avx512_license();
        assert!(!use_avx512_blas3(16, 16, 16, false));
        assert!(!use_avx512_blas3(32, 32, 64, false));
        assert!(!use_avx512_blas3(32, 32, 64, true));
        assert_eq!(avx512_scratch_elems(8, 8, 8, Par::Seq, false), 0);
        assert_eq!(avx512_scratch_elems(8, 8, 8, Par::Seq, true), 0);

        // Smoothness & layout-symmetry of `use_avx512_blas3_for` across odd/neighbor sizes.
        for heavy in [false, true] {
            for &d in &[31_usize, 32, 33, 63, 64, 65] {
                assert!(!use_avx512_blas3_for(d, d, d, false, heavy));
            }
            for &d in &[127_usize, 128, 129, 130] {
                assert!(use_avx512_blas3_for(d, d, d, false, heavy));
            }
            assert!(!use_avx512_blas3_for(4096, 32, 32, false, heavy));
            assert!(!use_avx512_blas3_for(32, 4096, 32, false, heavy));
            assert!(!use_avx512_blas3_for(24, 476, 76, false, heavy));
            assert!(!use_avx512_blas3_for(476, 24, 76, false, heavy));
            assert!(!use_avx512_blas3_for(76, 476, 24, false, heavy));
            assert!(!use_avx512_blas3_for(63, 63, 63, true, heavy));
            for &(m, n, k) in &[(65, 130, 64), (129, 64, 96), (255, 65, 128)] {
                assert_eq!(
                    use_avx512_blas3_for(m, n, k, false, heavy),
                    use_avx512_blas3_for(n, m, k, false, heavy),
                );
            }
        }
        assert!(use_avx512_blas3_for(64, 64, 64, true, false));
        assert!(use_avx512_blas3_for(65, 65, 65, true, false));

        // Monotonicity and `% 8 == 0` alignment of `avx512_scratch_elems`.
        let dims: &[usize] = if cfg!(miri) {
            &[1, 16, 17, 24, 33]
        } else {
            &[1, 16, 31, 64, 127, 128, 257, 513]
        };
        let pars = [Par::Seq, Par::Threads(2), Par::Threads(4)];
        for &sym in &[false, true] {
            for &par in &pars {
                for &m in dims {
                    for &n in dims {
                        let (m_eff, n_eff) = if sym { (n, n) } else { (m, n) };
                        let mut prev_k = 0_usize;
                        for &k in dims {
                            let s = avx512_scratch_elems(m_eff, n_eff, k, par, sym);
                            assert_eq!(s % 8, 0, "scratch alignment ({m_eff},{n_eff},{k})");
                            assert!(s >= prev_k, "k-monotonicity ({m_eff},{n_eff},{k})");
                            if m_eff > 1 {
                                assert!(
                                    s >= avx512_scratch_elems(m_eff - 1, n_eff, k, par, sym),
                                    "m-monotonicity ({m_eff},{n_eff},{k})"
                                );
                            }
                            if n_eff > 1 {
                                assert!(
                                    s >= avx512_scratch_elems(m_eff, n_eff - 1, k, par, sym),
                                    "n-monotonicity ({m_eff},{n_eff},{k})"
                                );
                            }
                            assert!(
                                s >= avx512_scratch_elems(m_eff, n_eff, k, Par::Seq, sym),
                                "seq<=par monotonicity"
                            );
                            prev_k = s;
                        }
                    }
                }
            }
            for &n in dims {
                for &k in dims {
                    let s2 = avx512_scratch_elems(n, n, k, Par::Threads(2), sym);
                    let s4 = avx512_scratch_elems(n, n, k, Par::Threads(4), sym);
                    assert!(s4 >= s2, "worker monotonicity ({n},{k})");
                }
            }
        }

        // Tall-skinny sequential queries (e.g. sparse supernodal panels `m >> n`) must match
        // primary `pa(m.min(mc_cap)) + pad + pb(n.min(nc_cap))` and never inflate `pb` to `m`.
        let tall_k = 240_usize.min(KC);
        let expected_tall = (packed_panel_elems::<MR_512>(256, tall_k).next_multiple_of(8)
            + L1D_PHASE_PAD_F64
            + packed_panel_elems::<NR_512>(240, tall_k).next_multiple_of(8))
        .next_multiple_of(8);
        let got_tall = seq_scratch_elems_512(256, 1536, 1200, 240, 240);
        assert_eq!(got_tall, expected_tall);
        assert!(got_tall < packed_panel_elems::<NR_512>(1200, tall_k).next_multiple_of(8));

        // Behavioral proof: fixed `WorkspaceFrame` sized strictly to `avx512_scratch_elems`
        // succeeds with 0-ULP parity on both col-major and row-major rectangular GEMMs.
        if has_avx512() {
            let rect_dims: &[(usize, usize, usize)] = if cfg!(miri) {
                &[(19, 9, 17), (9, 19, 17), (33, 17, 17), (17, 33, 17)]
            } else {
                &[(129, 33, 65), (33, 129, 65)]
            };
            let mut ref_ws = Workspace::new();
            for &(m, n, k) in rect_dims {
                let bytes =
                    Workspace::bytes_for::<f64>(avx512_scratch_elems(m, n, k, Par::Seq, false))
                        .unwrap();
                for c_rm in [false, true] {
                    let a = make_mat(m, k, c_rm, 11);
                    let b = make_mat(k, n, !c_rm, 13);
                    let mut c_got = make_mat(m, n, c_rm, 17);
                    let mut c_ref = c_got.clone();
                    let mut exact_ws = Workspace::with_capacity_bytes(bytes).unwrap();
                    gemm_avx512(
                        0.25,
                        c_got.as_mut(),
                        -0.75,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut exact_ws.scope(),
                    )
                    .unwrap();
                    gemm_scalar_into(
                        0.25,
                        c_ref.as_mut(),
                        -0.75,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ref_ws,
                    )
                    .unwrap();
                    assert_bitwise_eq(
                        c_got.as_ref(),
                        c_ref.as_ref(),
                        &format!("tight-scratch rect gemm ({m},{n},{k}) c_rm={c_rm}"),
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,fma")]
    fn check_transpose8x8_and_masked_epilogue() {
        let cols: [[f64; 8]; 8] =
            std::array::from_fn(|j| std::array::from_fn(|i| (i * 10 + j + 1) as f64));
        let vecs = cols.map(|c| loadu_pd8(&c));
        let rows = transpose8x8_from(|i| vecs[i]);
        for (i, &rv) in rows.iter().enumerate() {
            let mut got = [0.0_f64; 8];
            storeu_pd8(&mut got, rv);
            for (j, &g) in got.iter().enumerate() {
                assert_eq!(g.to_bits(), cols[j][i].to_bits(), "transpose ({i},{j})");
            }
        }

        let src_vals = [1.5, -2.25, 3.75, -4.5, 5.125, -6.0, 7.25, -8.5];
        let v = loadu_pd8(&src_vals);
        for s0 in 0..8 {
            for s1 in (s0 + 1)..=8 {
                let len = s1 - s0;
                for &alpha in &[1.0_f64, -1.25] {
                    for &eff in &[0.0_f64, 1.0, -0.5] {
                        let mut buf = [f64::NAN; 12];
                        let base_init = [10.0, -20.0, 30.0, -40.0, 50.0, -60.0, 70.0, -80.0];
                        if eff != 0.0 {
                            buf[2..2 + len].copy_from_slice(&base_init[s0..s1]);
                        }
                        let av = std::arch::x86_64::_mm512_set1_pd(alpha);
                        let ev = std::arch::x86_64::_mm512_set1_pd(eff);
                        commit_half_subrange_avx512(
                            &mut buf[2..2 + len],
                            v,
                            (s0, len),
                            (av, ev),
                            (alpha, eff),
                        );
                        assert!(buf[0].is_nan() && buf[1].is_nan());
                        for slot in &buf[2 + len..] {
                            assert!(slot.is_nan(), "clobbered sentinel past subslice");
                        }
                        for idx in 0..len {
                            let want = if eff == 0.0 {
                                alpha * src_vals[s0 + idx]
                            } else if eff == 1.0 {
                                alpha.mul_add(src_vals[s0 + idx], base_init[s0 + idx])
                            } else {
                                alpha.mul_add(src_vals[s0 + idx], eff * base_init[s0 + idx])
                            };
                            assert_eq!(
                                buf[2 + idx].to_bits(),
                                want.to_bits(),
                                "masked subrange [{s0}..{s1}) alpha={alpha} eff={eff} idx={idx}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transpose8x8_and_masked_epilogue_subranges() {
        if !has_avx512() {
            return;
        }
        // SAFETY: `has_avx512()` verified AVX-512F/DQ/VL + FMA above.
        unsafe { check_transpose8x8_and_masked_epilogue() };
    }

    #[test]
    fn gemm_avx512_0ulp_parity_all_layouts_and_edges() {
        if !has_avx512() {
            return;
        }
        let dims: &[(usize, usize, usize)] = if cfg!(miri) {
            &[
                (1, 1, 1),
                (7, 9, 15),
                (16, 8, 16),
                (17, 15, 17),
                (24, 17, 19),
            ]
        } else {
            &[
                (1, 1, 1),
                (7, 8, 7),
                (8, 7, 15),
                (15, 16, 16),
                (16, 15, 17),
                (17, 23, 24),
                (24, 31, 32),
                (32, 33, 33),
                (48, 48, 48),
                (63, 64, 65),
                (65, 17, 255),
                (17, 65, 256),
                (33, 25, 257),
            ]
        };

        let mut ws = Workspace::new();
        for &(m, n, k) in dims {
            for a_rm in [false, true] {
                for b_rm in [false, true] {
                    for c_rm in [false, true] {
                        let a = make_mat(m, k, a_rm, 1);
                        let b = make_mat(k, n, b_rm, 2);
                        for &(alpha, beta) in &[(1.0, 0.0), (-0.75, 1.0), (0.5, -0.25)] {
                            let mut c_got = if beta == 0.0 {
                                let mut m_nan = make_mat(m, n, c_rm, 3);
                                m_nan.as_mut().fill(f64::NAN);
                                m_nan
                            } else {
                                make_mat(m, n, c_rm, 3)
                            };
                            let mut c_ref = c_got.clone();

                            let bytes = Workspace::bytes_for::<f64>(avx512_scratch_elems(
                                m,
                                n,
                                k,
                                Par::Seq,
                                false,
                            ))
                            .unwrap();
                            let mut exact_ws = Workspace::with_capacity_bytes(bytes).unwrap();
                            gemm_avx512(
                                beta,
                                c_got.as_mut(),
                                alpha,
                                a.as_ref(),
                                b.as_ref(),
                                Par::Seq,
                                &mut exact_ws.scope(),
                            )
                            .unwrap();
                            gemm_scalar_into(
                                beta,
                                c_ref.as_mut(),
                                alpha,
                                a.as_ref(),
                                b.as_ref(),
                                Par::Seq,
                                &mut ws,
                            )
                            .unwrap();
                            assert_bitwise_eq(
                                c_got.as_ref(),
                                c_ref.as_ref(),
                                &format!(
                                    "gemm ({m},{n},{k}) layouts=({a_rm},{b_rm},{c_rm}) a={alpha} b={beta}"
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gemmt_avx512_0ulp_parity_and_nan_poisoned_triangles() {
        if !has_avx512() {
            return;
        }
        let cases: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 1), (7, 9), (16, 17), (17, 19)]
        } else {
            &[
                (1, 7),
                (7, 8),
                (8, 15),
                (15, 16),
                (16, 17),
                (17, 23),
                (24, 31),
                (32, 33),
                (48, 64),
                (65, 257),
            ]
        };

        for &(n, k) in cases {
            for c_rm in [false, true] {
                let a = make_mat(n, k, c_rm, 11);
                let b = make_mat(k, n, !c_rm, 13);
                for lower in [true, false] {
                    for &(alpha, beta) in &[(1.0, 0.0), (-0.5, 1.0), (0.75, -0.5)] {
                        let poison = f64::from_bits(0x7ff8_0000_0000_0042);
                        let mut c_got = make_mat(n, n, c_rm, 17);
                        for j in 0..n {
                            for i in 0..n {
                                let inactive = if lower { i < j } else { i > j };
                                if inactive || beta == 0.0 {
                                    c_got[(i, j)] = poison;
                                }
                            }
                        }
                        let mut c_ref = c_got.clone();

                        let bytes = Workspace::bytes_for::<f64>(avx512_scratch_elems(
                            n,
                            n,
                            k,
                            Par::Seq,
                            true,
                        ))
                        .unwrap();
                        let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
                        if lower {
                            gemmt_avx512_with_frame::<true>(
                                beta,
                                c_got.as_mut(),
                                alpha,
                                a.as_ref(),
                                b.as_ref(),
                                Par::Seq,
                                ws.scope(),
                            )
                            .unwrap();
                        } else {
                            gemmt_avx512_with_frame::<false>(
                                beta,
                                c_got.as_mut(),
                                alpha,
                                a.as_ref(),
                                b.as_ref(),
                                Par::Seq,
                                ws.scope(),
                            )
                            .unwrap();
                        }

                        for j in 0..n {
                            for i in 0..n {
                                let active = if lower { i >= j } else { i <= j };
                                if !active {
                                    assert_eq!(
                                        c_got[(i, j)].to_bits(),
                                        poison.to_bits(),
                                        "gemmt lower={lower} ({n},{k}) touched inactive ({i},{j})"
                                    );
                                    continue;
                                }
                                let mut slot = c_ref[(i, j)];
                                for p0 in (0..k).step_by(KC) {
                                    let p1 = (p0 + KC).min(k);
                                    let mut acc = 0.0_f64;
                                    for p in p0..p1 {
                                        acc = a[(i, p)].mul_add(b[(p, j)], acc);
                                    }
                                    if p0 == 0 && beta == 0.0 {
                                        slot = alpha * acc;
                                    } else if p0 == 0 && beta != 1.0 {
                                        slot = alpha.mul_add(acc, beta * slot);
                                    } else {
                                        slot = alpha.mul_add(acc, slot);
                                    }
                                }
                                c_ref[(i, j)] = slot;
                                assert_eq!(
                                    c_got[(i, j)].to_bits(),
                                    c_ref[(i, j)].to_bits(),
                                    "gemmt lower={lower} ({n},{k}) c_rm={c_rm} a={alpha} b={beta} at ({i},{j})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn syrk_syr2k_and_gram_xtwx_avx512_0ulp_symmetry_and_nan_isolation() {
        if !has_avx512() {
            return;
        }
        let cases: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 1), (7, 9), (16, 17), (17, 19)]
        } else {
            &[
                (1, 7),
                (7, 8),
                (15, 16),
                (16, 17),
                (17, 23),
                (31, 32),
                (33, 48),
                (63, 64),
                (65, 257),
            ]
        };

        let mut ws = Workspace::new();
        let poison = f64::from_bits(0x7ff8_0000_0000_0099);
        for &(n, k) in cases {
            for rm in [false, true] {
                let a = make_mat(n, k, rm, 23);
                let b = make_mat(n, k, !rm, 29);

                for &(alpha, beta) in &[(1.0, 0.0), (-0.5, 0.75)] {
                    let mut c_got = make_mat(n, n, rm, 31);
                    if beta == 0.0 {
                        c_got.as_mut().fill(poison);
                    }
                    let mut c_ref = c_got.clone();
                    syrk_avx512(
                        beta,
                        c_got.as_mut(),
                        alpha,
                        a.as_ref(),
                        true,
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();
                    syrk_scalar_into(beta, c_ref.as_mut(), alpha, a.as_ref(), Par::Seq, &mut ws)
                        .unwrap();
                    assert_bitwise_symmetric(c_got.as_ref(), &format!("syrk ({n},{k})"));
                    assert_bitwise_eq(
                        c_got.as_ref(),
                        c_ref.as_ref(),
                        &format!("syrk ({n},{k}) rm={rm} a={alpha} b={beta}"),
                    );
                }

                for &(alpha, beta) in &[(1.0, 0.0), (-0.5, 1.0)] {
                    let mut c1_got = make_mat(n, n, rm, 37);
                    for j in 0..n {
                        for i in 0..j {
                            c1_got[(i, j)] = poison;
                        }
                    }
                    let mut c1_ref = c1_got.clone();
                    let mut c2_got = c1_got.clone();
                    let mut c2_ref = c1_got.clone();

                    syrk_avx512(
                        beta,
                        c1_got.as_mut(),
                        alpha,
                        a.as_ref(),
                        false,
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();
                    syrk_lower_scalar_into(
                        beta,
                        c1_ref.as_mut(),
                        alpha,
                        a.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();

                    syr2k_lower_avx512(
                        beta,
                        c2_got.as_mut(),
                        alpha,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();
                    syr2k_lower_scalar_into(
                        beta,
                        c2_ref.as_mut(),
                        alpha,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                    .unwrap();

                    for j in 0..n {
                        for i in 0..n {
                            if i < j {
                                assert_eq!(c1_got[(i, j)].to_bits(), poison.to_bits());
                                assert_eq!(c2_got[(i, j)].to_bits(), poison.to_bits());
                            } else {
                                assert_eq!(
                                    c1_got[(i, j)].to_bits(),
                                    c1_ref[(i, j)].to_bits(),
                                    "syrk_lower ({n},{k}) at ({i},{j})"
                                );
                                assert_eq!(
                                    c2_got[(i, j)].to_bits(),
                                    c2_ref[(i, j)].to_bits(),
                                    "syr2k_lower ({n},{k}) at ({i},{j})"
                                );
                            }
                        }
                    }
                }

                let x = make_mat(k, n, rm, 41);
                let weights: Vec<f64> = (0..k)
                    .map(|t| match t % 5 {
                        0 => 0.0,
                        1 => -0.75,
                        2 => 1.375,
                        3 => -2.125,
                        _ => 0.5,
                    })
                    .collect();
                let mut g_got = make_mat(n, n, !rm, 43);
                g_got.as_mut().fill(poison);
                let mut g_ref = g_got.clone();
                gram_xtwx_avx512(g_got.as_mut(), x.as_ref(), &weights, Par::Seq, &mut ws).unwrap();
                gram_xtwx_scalar_into(g_ref.as_mut(), x.as_ref(), &weights, Par::Seq, &mut ws)
                    .unwrap();
                assert_bitwise_symmetric(g_got.as_ref(), &format!("gram_xtwx ({n},{k})"));
                assert_bitwise_eq(
                    g_got.as_ref(),
                    g_ref.as_ref(),
                    &format!("gram_xtwx ({n},{k}) rm={rm}"),
                );
            }
        }
    }

    #[test]
    fn trsm_panel_avx512_0ulp_parity_and_upper_nan_isolation() {
        if !has_avx512() {
            return;
        }
        let cases: &[(usize, usize)] = if cfg!(miri) {
            &[(15, 8), (16, 7), (16, 8), (17, 9), (32, 16)]
        } else {
            &[
                (15, 8),
                (16, 7),
                (16, 8),
                (17, 9),
                (32, 16),
                (48, 48),
                (65, 64),
            ]
        };

        for &(m, k) in cases {
            let mut l = Mat::from_fn(k, k, |i, j| {
                if i < j {
                    f64::NAN
                } else if i == j {
                    2.5 + (i % 7) as f64 * 0.25
                } else {
                    (((i * 5 + j * 3) % 11) as f64 - 5.0) * 0.0625
                }
            });
            if k >= 8 {
                l[(7, 7)] = 0.125;
            }
            let b_init = make_mat(m, k, false, 53);
            let mut b_got = b_init.clone();
            let (rows, cols) = trsm_panel_avx512(l.as_ref(), b_got.as_mut()).unwrap();
            if m < MR_512 || k < NR_512 {
                assert_eq!((rows, cols), (0, 0));
                assert_bitwise_eq(b_got.as_ref(), b_init.as_ref(), "trsm fallback untouched");
                continue;
            }
            assert_eq!(rows, (m / MR_512) * MR_512);
            assert_eq!(cols, (k / NR_512) * NR_512);

            let mut b_ref = b_init.clone();
            for j in 0..cols {
                let diag = l[(j, j)];
                for i in 0..rows {
                    let mut x = b_ref[(i, j)];
                    for p in 0..j {
                        x = (-l[(j, p)]).mul_add(b_ref[(i, p)], x);
                    }
                    b_ref[(i, j)] = x / diag;
                }
            }
            assert_bitwise_eq(
                b_got.as_ref(),
                b_ref.as_ref(),
                &format!("trsm_panel_avx512 ({m},{k})"),
            );
        }
    }

    #[test]
    fn avx512_fused_checked_gemm_and_gemmt_0ulp_and_fail_closed_rollback() {
        if !has_avx512() {
            return;
        }
        let (m, n, k) = if cfg!(miri) {
            (21, 25, 19)
        } else {
            (131, 130, 259)
        };
        let mut ws = Workspace::new();

        // 1. 0-ULP parity across col-major and row-major layouts (including submatrix with NaN pad).
        for a_rm in [false, true] {
            for b_rm in [false, true] {
                for c_rm in [false, true] {
                    let a_big = make_mat(m + 2, k + 2, a_rm, 111);
                    let mut a_pad = a_big.clone();
                    a_pad[(0, 0)] = f64::NAN;
                    a_pad[(m + 1, k + 1)] = f64::INFINITY;
                    let a = a_pad.as_ref().submatrix(1, 1, m, k).unwrap();
                    let b = make_mat(k, n, b_rm, 113);
                    for &(alpha, beta) in &[(1.0, 0.0), (-0.75, 0.5)] {
                        let mut c_got = make_mat(m, n, c_rm, 115);
                        if beta == 0.0 {
                            c_got.as_mut().fill(f64::NAN);
                        }
                        let mut c_ref = c_got.clone();
                        assert!(try_gemm_fused_checked_avx512(
                            beta,
                            &mut c_got.as_mut(),
                            alpha,
                            a,
                            b.as_ref(),
                            Par::Seq,
                            &mut ws,
                        ));
                        gemm_scalar_into(
                            beta,
                            c_ref.as_mut(),
                            alpha,
                            a,
                            b.as_ref(),
                            Par::Seq,
                            &mut ws,
                        )
                        .unwrap();
                        assert_bitwise_eq(c_got.as_ref(), c_ref.as_ref(), "fused checked gemm");
                    }
                }
            }
        }

        // 2. Fail-closed rollback: `C` stays bitwise untouched on non-ordinary inputs everywhere.
        let bad_vals = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
            f64::MAX,
        ];
        let a_base = make_mat(m, k, false, 121);
        let b_base = make_mat(k, n, true, 123);
        let c_init = make_mat(m, n, false, 125);
        for &bad in &bad_vals {
            // Fault inside panel (0,0) full strip, kc8..kc tail, remainder strip, and outer panel.
            for &(ri, ci) in &[(3, 2), (5, k.min(KC) - 1), (m - 1, 1), (m - 1, k - 1)] {
                let mut a_bad = a_base.clone();
                a_bad[(ri, ci)] = bad;
                let mut c = c_init.clone();
                assert!(!try_gemm_fused_checked_avx512(
                    0.5,
                    &mut c.as_mut(),
                    1.0,
                    a_bad.as_ref(),
                    b_base.as_ref(),
                    Par::Seq,
                    &mut ws,
                ));
                assert_bitwise_eq(c.as_ref(), c_init.as_ref(), "rollback on bad A");
            }
            for &(ri, ci) in &[(2, 3), (k.min(KC) - 1, 5), (1, n - 1), (k - 1, n - 1)] {
                let mut b_bad = b_base.clone();
                b_bad[(ri, ci)] = bad;
                let mut c = c_init.clone();
                assert!(!try_gemm_fused_checked_avx512(
                    0.5,
                    &mut c.as_mut(),
                    1.0,
                    a_base.as_ref(),
                    b_bad.as_ref(),
                    Par::Seq,
                    &mut ws,
                ));
                assert_bitwise_eq(c.as_ref(), c_init.as_ref(), "rollback on bad B");
            }
        }

        // 3. Fused checked triangular GEMMT preserves poisoned opposite triangle & rolls back active.
        let sq = if cfg!(miri) { 19 } else { 67 };
        let k_sq = if cfg!(miri) { 19 } else { 259 };
        let poison = f64::from_bits(0x7ff8_0000_0000_00aa);
        for c_rm in [false, true] {
            let a = make_mat(sq, k_sq, c_rm, 131);
            let b = make_mat(k_sq, sq, !c_rm, 133);
            for lower in [true, false] {
                let mut c_got = make_mat(sq, sq, c_rm, 137);
                for j in 0..sq {
                    for i in 0..sq {
                        if (lower && i < j) || (!lower && i > j) {
                            c_got[(i, j)] = poison;
                        }
                    }
                }
                let mut c_ref = c_got.clone();
                let ok = if lower {
                    try_gemmt_fused_checked_avx512::<true>(
                        0.5,
                        &mut c_got.as_mut(),
                        -1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                } else {
                    try_gemmt_fused_checked_avx512::<false>(
                        0.5,
                        &mut c_got.as_mut(),
                        -1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                };
                assert!(
                    ok,
                    "fused checked gemmt should ignore opposite-triangle NaN"
                );
                let bytes =
                    Workspace::bytes_for::<f64>(avx512_scratch_elems(sq, sq, k_sq, Par::Seq, true))
                        .unwrap();
                let mut gws = Workspace::with_capacity_bytes(bytes).unwrap();
                if lower {
                    gemmt_avx512_with_frame::<true>(
                        0.5,
                        c_ref.as_mut(),
                        -1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        gws.scope(),
                    )
                    .unwrap();
                } else {
                    gemmt_avx512_with_frame::<false>(
                        0.5,
                        c_ref.as_mut(),
                        -1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        gws.scope(),
                    )
                    .unwrap();
                }
                assert_bitwise_eq(c_got.as_ref(), c_ref.as_ref(), "fused checked gemmt parity");

                // Active-triangle fault must roll back without touching `C`.
                let mut c_bad = make_mat(sq, sq, c_rm, 139);
                c_bad[(sq / 2, sq / 2)] = f64::from_bits(1);
                let c_snap = c_bad.clone();
                let ok_bad = if lower {
                    try_gemmt_fused_checked_avx512::<true>(
                        0.5,
                        &mut c_bad.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                } else {
                    try_gemmt_fused_checked_avx512::<false>(
                        0.5,
                        &mut c_bad.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        &mut ws,
                    )
                };
                assert!(!ok_bad, "active subnormal in C must roll back");
                assert_bitwise_eq(c_bad.as_ref(), c_snap.as_ref(), "gemmt rollback untouched");
            }
        }
    }

    #[test]
    fn avx512_parallel_1t_eq_nt_0ulp_parity() {
        if !has_avx512() {
            return;
        }
        let cases: &[(usize, usize, usize)] = if cfg!(miri) {
            &[(24, 24, 17)]
        } else {
            &[(129, 129, 257), (256, 256, 257)]
        };
        let mut ws = Workspace::new();

        for &(m, n, k) in cases {
            for rm in [false, true] {
                let a = make_mat(m, k, rm, 61);
                let b = make_mat(k, n, !rm, 67);
                let b_sym = make_mat(n, k, !rm, 71);
                let x_gram = make_mat(k, n, rm, 73);
                let weights: Vec<f64> = (0..k).map(|t| (t % 7) as f64 - 2.5).collect();

                let mut g_seq = make_mat(m, n, rm, 79);
                gemm_avx512(
                    0.5,
                    g_seq.as_mut(),
                    -1.25,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();

                let mut s_seq = make_mat(n, n, rm, 83);
                syrk_avx512(
                    0.25,
                    s_seq.as_mut(),
                    1.5,
                    a.as_ref(),
                    true,
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();

                let mut sl_seq = make_mat(n, n, rm, 89);
                syrk_avx512(
                    0.25,
                    sl_seq.as_mut(),
                    1.5,
                    a.as_ref(),
                    false,
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();

                let mut s2_seq = make_mat(n, n, rm, 97);
                syr2k_lower_avx512(
                    0.25,
                    s2_seq.as_mut(),
                    -0.5,
                    a.as_ref(),
                    b_sym.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();

                let mut gr_seq = make_mat(n, n, rm, 101);
                gram_xtwx_avx512(
                    gr_seq.as_mut(),
                    x_gram.as_ref(),
                    &weights,
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();

                let mut gt_lo_seq = make_mat(n, n, rm, 103);
                let mut gt_hi_seq = make_mat(n, n, rm, 107);
                let gt_bytes = Workspace::bytes_for::<f64>(avx512_scratch_elems(
                    n,
                    n,
                    k,
                    Par::Threads(4),
                    true,
                ))
                .unwrap();
                let mut gt_ws = Workspace::with_capacity_bytes(gt_bytes).unwrap();
                gemmt_avx512_with_frame::<true>(
                    0.5,
                    gt_lo_seq.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    gt_ws.scope(),
                )
                .unwrap();
                gemmt_avx512_with_frame::<false>(
                    0.5,
                    gt_hi_seq.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    gt_ws.scope(),
                )
                .unwrap();

                for par in [Par::Threads(2), Par::Threads(4)] {
                    let mut g_par = make_mat(m, n, rm, 79);
                    gemm_avx512(
                        0.5,
                        g_par.as_mut(),
                        -1.25,
                        a.as_ref(),
                        b.as_ref(),
                        par,
                        &mut ws,
                    )
                    .unwrap();
                    assert_bitwise_eq(g_par.as_ref(), g_seq.as_ref(), "gemm 1T==NT");

                    let mut s_par = make_mat(n, n, rm, 83);
                    syrk_avx512(0.25, s_par.as_mut(), 1.5, a.as_ref(), true, par, &mut ws).unwrap();
                    assert_bitwise_eq(s_par.as_ref(), s_seq.as_ref(), "syrk 1T==NT");

                    let mut sl_par = make_mat(n, n, rm, 89);
                    syrk_avx512(0.25, sl_par.as_mut(), 1.5, a.as_ref(), false, par, &mut ws)
                        .unwrap();
                    assert_bitwise_eq(sl_par.as_ref(), sl_seq.as_ref(), "syrk_lower 1T==NT");

                    let mut s2_par = make_mat(n, n, rm, 97);
                    syr2k_lower_avx512(
                        0.25,
                        s2_par.as_mut(),
                        -0.5,
                        a.as_ref(),
                        b_sym.as_ref(),
                        par,
                        &mut ws,
                    )
                    .unwrap();
                    assert_bitwise_eq(s2_par.as_ref(), s2_seq.as_ref(), "syr2k_lower 1T==NT");

                    let mut gr_par = make_mat(n, n, rm, 101);
                    gram_xtwx_avx512(gr_par.as_mut(), x_gram.as_ref(), &weights, par, &mut ws)
                        .unwrap();
                    assert_bitwise_eq(gr_par.as_ref(), gr_seq.as_ref(), "gram_xtwx 1T==NT");

                    let mut gt_lo_par = make_mat(n, n, rm, 103);
                    gemmt_avx512_with_frame::<true>(
                        0.5,
                        gt_lo_par.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        par,
                        gt_ws.scope(),
                    )
                    .unwrap();
                    assert_bitwise_eq(gt_lo_par.as_ref(), gt_lo_seq.as_ref(), "gemmt_lo 1T==NT");

                    let mut gt_hi_par = make_mat(n, n, rm, 107);
                    gemmt_avx512_with_frame::<false>(
                        0.5,
                        gt_hi_par.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        par,
                        gt_ws.scope(),
                    )
                    .unwrap();
                    assert_bitwise_eq(gt_hi_par.as_ref(), gt_hi_seq.as_ref(), "gemmt_hi 1T==NT");
                }

                // Verify outer `Par::with_batch` scope reuse maintains exact 0-ULP parity.
                let mut g_batch = make_mat(m, n, rm, 79);
                let mut s_batch = make_mat(n, n, rm, 83);
                Par::Threads(4).with_batch(|batch| {
                    batch.run(|p| {
                        gemm_avx512(
                            0.5,
                            g_batch.as_mut(),
                            -1.25,
                            a.as_ref(),
                            b.as_ref(),
                            p,
                            &mut ws,
                        )
                        .unwrap();
                        syrk_avx512(0.25, s_batch.as_mut(), 1.5, a.as_ref(), true, p, &mut ws)
                            .unwrap();
                    });
                });
                assert_bitwise_eq(g_batch.as_ref(), g_seq.as_ref(), "gemm outer with_batch");
                assert_bitwise_eq(s_batch.as_ref(), s_seq.as_ref(), "syrk outer with_batch");
            }
        }
    }
}
