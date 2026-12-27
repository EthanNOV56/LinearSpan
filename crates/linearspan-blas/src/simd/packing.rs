//! Pure-safe BLIS 64-byte aligned panel packing parameterized across ISA microkernel
//! geometries (`(MR, NR) = (8, 6)` on `x86_64` AVX2, `(8, 4)` on `aarch64` NEON, and
//! arbitrary const-generic `(TILE_MR, TILE_NR)`), fused weighted Gram packing (`O(1)` in `n`,
//! zero `n x p` `wx` allocation), and cache-blocking geometry / scratch sizing.
//!
//! Contains strictly zero `unsafe` code. All buffers come from [`linearspan_core::WorkspaceFrame`]
//! 64-byte aligned slices or stack micro-tiles.
#![forbid(unsafe_code)]

use linearspan_core::MatRef;

/// Active ISA microkernel row register tile (`2` AVX2 `__m256d` vectors on `x86_64` or
/// `4` NEON `float64x2_t` vectors on `aarch64` = `8` `f64` lanes).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const MR: usize = 8;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) const MR: usize = 4;

/// Active ISA microkernel column register tile (`6` columns -> `12` YMM accumulators on
/// `x86_64` AVX2; `4` columns -> `16` 128-bit `v0..v31` accumulators on `aarch64` NEON).
#[cfg(target_arch = "x86_64")]
pub(crate) const NR: usize = 6;
#[cfg(not(target_arch = "x86_64"))]
pub(crate) const NR: usize = 4;

// An 8-row and a 6-column strip of this depth take 28 KiB together.
// Kept fixed as a compile-time reduction constant so Par::Seq, 1T == NT,
// and scalar vs SIMD remain 0-ULP bit-identical across all machines.
pub(crate) use super::PRODUCT_DEPTH as KC;

/// Portable L2/L3 cache byte defaults used when runtime cache topology is unavailable.
#[cfg(not(miri))]
const DEFAULT_L2_BYTES: usize = 512 * 1024;
#[cfg(not(miri))]
const DEFAULT_L3_BYTES: usize = 8 * 1024 * 1024;

/// Analytical bounds for cache-derived L2 panel height `MC` (multiple of `2 * MR = 16`)
/// and L3 panel width `NC` (multiple of `NR = 6`).
///
/// Per Goto & van de Geijn (2008) and BLIS (Low et al., 2016), the packed `A` panel
/// (`MC * KC * sizeof(f64)`) must fit within BOTH ~50% of per-thread L2 cache AND the
/// L1 data TLB working set (~64 4 KiB pages = 256 KiB, capping `MC` at `128` for `KC = 256`).
#[cfg(not(miri))]
pub(crate) const MC_MIN: usize = 64;
#[cfg(not(miri))]
pub(crate) const MC_MAX: usize = 128;
#[cfg(not(miri))]
pub(crate) const NC_MIN: usize = 384;
#[cfg(not(miri))]
pub(crate) const NC_MAX: usize = 1536;

#[cfg(miri)]
pub(crate) const MC_MIN: usize = 16;
#[cfg(miri)]
pub(crate) const NC_MIN: usize = 24;
#[cfg(all(miri, feature = "rayon"))]
pub(crate) const NC_MAX: usize = 24;

/// Maximum leading dimension / outer extent for unpacked compact streaming kernels
/// (bounded to limit L1d/TLB stride conflict misses independently of L2 capacity).
#[cfg(all(not(miri), target_arch = "x86_64"))]
pub(crate) const STREAM_DIM_MAX: usize = 256;
#[cfg(all(miri, target_arch = "x86_64"))]
pub(crate) const STREAM_DIM_MAX: usize = 32;

/// Derive BLIS cache-blocking `(MC, NC)` for an arbitrary `(mr, nr)` microkernel tile from
/// per-thread L2 and shared L3 capacities for the fixed reduction depth [`KC`].
///
/// - Packed `A` (`MC * KC * 8` bytes) targets ~50% of per-thread L2, rounded down to a
///   multiple of `2 * mr` and clamped to `[MC_MIN, MC_MAX]`.
/// - Packed `B` (`KC * NC * 8` bytes) targets ~25% of shared L3, rounded down to a
///   multiple of `nr` and clamped to `[NC_MIN, NC_MAX]`.
#[cfg(not(miri))]
#[must_use]
pub(crate) const fn derive_blocking_for(
    mr: usize,
    nr: usize,
    l2_bytes: Option<usize>,
    l3_bytes: Option<usize>,
) -> (usize, usize) {
    let elem_col_bytes = KC * size_of::<f64>();
    let l2 = match l2_bytes {
        Some(v) if v > 0 => v,
        _ => DEFAULT_L2_BYTES,
    };
    let l3 = match l3_bytes {
        Some(v) if v > 0 => v,
        _ => DEFAULT_L3_BYTES,
    };
    let mc_unit = 2 * mr;
    let mc_min = MC_MIN.div_ceil(mc_unit) * mc_unit;
    let mc_max = (MC_MAX / mc_unit) * mc_unit;
    let mc_raw = (l2 / 2) / elem_col_bytes;
    let mc_aligned = (mc_raw / mc_unit) * mc_unit;
    let mc = if mc_aligned < mc_min {
        mc_min
    } else if mc_aligned > mc_max {
        mc_max
    } else {
        mc_aligned
    };

    let nc_min = NC_MIN.div_ceil(nr) * nr;
    let nc_max = (NC_MAX / nr) * nr;
    let nc_raw = (l3 / 4) / elem_col_bytes;
    let nc_aligned = (nc_raw / nr) * nr;
    let nc = if nc_aligned < nc_min {
        nc_min
    } else if nc_aligned > nc_max {
        nc_max
    } else {
        nc_aligned
    };
    (mc, nc)
}

/// Derive BLIS cache-blocking `(MC, NC)` for the active target `(MR, NR)` microkernel tile.
#[cfg(not(miri))]
#[must_use]
pub(crate) const fn derive_blocking(
    l2_bytes: Option<usize>,
    l3_bytes: Option<usize>,
) -> (usize, usize) {
    derive_blocking_for(MR, NR, l2_bytes, l3_bytes)
}

#[cfg(not(miri))]
#[inline]
fn detect_arch_cache_sizes() -> (Option<usize>, Option<usize>) {
    #[cfg(target_arch = "x86_64")]
    {
        super::x86_avx2_direct::detect_cache_sizes()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (None, None)
    }
}

/// Process-wide cached `(MC, NC)` blocking derived from architectural cache capacities.
#[inline]
#[must_use]
pub(crate) fn cache_blocking() -> (usize, usize) {
    #[cfg(miri)]
    {
        (MC_MIN, NC_MIN)
    }
    #[cfg(not(miri))]
    {
        static BLOCKING: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
        *BLOCKING.get_or_init(|| {
            let (l2, l3) = detect_arch_cache_sizes();
            derive_blocking(l2, l3)
        })
    }
}

/// Active cache-derived L2 panel height `MC`.
#[inline]
#[must_use]
pub(crate) fn mc() -> usize {
    cache_blocking().0
}

/// Maximum outer dimension for zero-pack direct register-tiled small GEMM / SYRK.
#[cfg(target_arch = "x86_64")]
pub(crate) const DIRECT_SMALL_DIM_MAX: usize = 32;

/// Maximum inner reduction dimension `k` for zero-pack direct register-tiled small GEMM / SYRK.
#[cfg(target_arch = "x86_64")]
pub(crate) const DIRECT_SMALL_K_MAX: usize = MICRO_KC;

/// Maximum `m * n * k` work volume using the direct/stack small-matrix fast path without
/// touching `Workspace` panel allocation.
pub(crate) const SMALL_MNK_MAX: usize = 4_096;

/// Portable L1d work bound capping `min(m, n, k) <= SMALL_DIM_MAX` small-GEMM classification so
/// tall/wide-thin products (e.g. `10000x16x16` and Woodbury `5000x64x16`) route into fused
/// BLIS / AVX-512 direct kernels instead of small-matrix fallback.
pub(crate) const SMALL_WORK_MAX: usize = 32_768;

/// Dimension threshold `min(m, n, k) <= 16` activating the small-matrix fast path when total
/// work stays within [`SMALL_WORK_MAX`].
pub(crate) const SMALL_DIM_MAX: usize = 16;

/// Stack micro-panel reduction sub-chunk (`8 * 64 * 8 = 4 KiB` for `A`, `6 * 64 * 8 = 3 KiB`
/// for `B`). Divides `KC` evenly so YMM accumulators stay live across the entire `KC` block
/// and produce 0-ULP identical results to full BLIS workspace packing.
#[cfg(not(miri))]
pub(crate) const MICRO_KC: usize = 64;
#[cfg(miri)]
pub(crate) const MICRO_KC: usize = 16;

/// Returns `true` when `(m, n, k)` should bypass full BLIS `Workspace` panel packing in `gemm`.
#[inline]
#[must_use]
pub(crate) const fn is_small_gemm(m: usize, n: usize, k: usize) -> bool {
    let work = m.saturating_mul(n).saturating_mul(k);
    work <= SMALL_MNK_MAX
        || ((m <= SMALL_DIM_MAX || n <= SMALL_DIM_MAX || k <= SMALL_DIM_MAX)
            && work <= SMALL_WORK_MAX)
}

/// Returns `true` when a symmetric `n x n` rank-`k` update (`syrk` / `gram_xtwx`) should run
/// via the stack small-matrix fast path without `Workspace` packing.
#[inline]
#[must_use]
pub(crate) const fn is_small_symmetric(n: usize, k: usize) -> bool {
    n.saturating_mul(n).saturating_mul(k) <= SMALL_MNK_MAX || n <= SMALL_DIM_MAX
}

/// Round `len` up to the next multiple of `TILE`.
#[inline]
#[must_use]
pub(crate) const fn round_up_tile<const TILE: usize>(len: usize) -> usize {
    len.div_ceil(TILE) * TILE
}

/// Round `m` up to the next multiple of [`MR`].
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub(crate) const fn round_up_mr(m: usize) -> usize {
    round_up_tile::<MR>(m)
}

/// Round `n` up to the next multiple of [`NR`].
#[cfg(feature = "rayon")]
#[inline]
#[must_use]
pub(crate) const fn round_up_nr(n: usize) -> usize {
    round_up_tile::<NR>(n)
}

/// Required `f64` elements for a packed panel of `extent x kc` tiled by `TILE`.
#[inline]
#[must_use]
pub(crate) const fn packed_panel_elems<const TILE: usize>(extent: usize, kc: usize) -> usize {
    round_up_tile::<TILE>(extent) * kc
}

/// Required `f64` elements for a packed `mc x kc` `A` panel (`round_up_tile::<MR>(mc) * kc`).
#[inline]
#[must_use]
pub(crate) const fn packed_a_elems(mc: usize, kc: usize) -> usize {
    packed_panel_elems::<MR>(mc, kc)
}

/// Required `f64` elements for a packed `kc x nc` `B` panel (`round_up_tile::<NR>(nc) * kc`).
#[inline]
#[must_use]
pub(crate) const fn packed_b_elems(nc: usize, kc: usize) -> usize {
    packed_panel_elems::<NR>(nc, kc)
}

/// Elements of `f64` scratch required by a single sequential BLIS slab of shape `(m, n, k)`
/// for an arbitrary `(mr, nr)` microkernel tile and `(mc_cap, nc_cap)` blocking bounds.
#[inline]
#[must_use]
pub(crate) const fn slab_scratch_elems_for(
    mr: usize,
    nr: usize,
    mc_cap: usize,
    nc_cap: usize,
    m: usize,
    n: usize,
    k: usize,
) -> usize {
    if m == 0 || n == 0 || k == 0 {
        return 0;
    }
    let mc = if m < mc_cap { m } else { mc_cap };
    let nc = if n < nc_cap { n } else { nc_cap };
    let kc = if k < KC { k } else { KC };
    let pa = mc.div_ceil(mr) * mr * kc;
    let pb = nc.div_ceil(nr) * nr * kc;
    // Every slab starts at a fresh cache line even with odd reduction depths.
    (pa + pb).next_multiple_of(8)
}

/// Elements of `f64` scratch required by a single sequential BLIS slab of shape `(m, n, k)`
/// on the active target `(MR, NR)` microkernel tile.
#[inline]
#[must_use]
pub(crate) fn blis_single_slab_scratch_elems(m: usize, n: usize, k: usize) -> usize {
    let (mc_cap, nc_cap) = cache_blocking();
    slab_scratch_elems_for(MR, NR, mc_cap, nc_cap, m, n, k)
}

/// Pack a single `mr_rem x kc` (`mr_rem <= TILE_MR`) micro-panel of
/// `a[r0..r0 + mr_rem, k0..k0 + kc]` into `dst[..TILE_MR * kc]` with zero-padded remainder lanes.
#[inline]
pub(crate) fn pack_a_micro<const TILE_MR: usize>(
    a: MatRef<'_, f64>,
    r0: usize,
    mr_rem: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    let strip = &mut dst[..TILE_MR * kc];
    if mr_rem == TILE_MR {
        if let Some((data, lda)) = a.try_strided_col_major() {
            for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
                let col_off = (k0 + p) * lda + r0;
                chunk.copy_from_slice(&data[col_off..col_off + TILE_MR]);
            }
            return;
        }
        if let Some((data, lda)) = a.try_strided_row_major() {
            let rows: [&[f64]; TILE_MR] = std::array::from_fn(|d| {
                let off = (r0 + d) * lda + k0;
                &data[off..off + kc]
            });
            for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
                for (slot, row_s) in chunk.iter_mut().zip(rows.iter()) {
                    *slot = row_s[p];
                }
            }
            return;
        }

        for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            for (d, slot) in chunk.iter_mut().enumerate() {
                *slot = a[(r0 + d, kp)];
            }
        }
        return;
    }

    if mr_rem == 0 {
        strip.fill(0.0);
        return;
    }
    if let Some((data, lda)) = a.try_strided_col_major() {
        for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
            let col_off = (k0 + p) * lda + r0;
            chunk[..mr_rem].copy_from_slice(&data[col_off..col_off + mr_rem]);
            chunk[mr_rem..].fill(0.0);
        }
        return;
    }
    if let Some((data, lda)) = a.try_strided_row_major() {
        strip.fill(0.0);
        let chunks = strip.as_chunks_mut::<TILE_MR>().0;
        for d in 0..mr_rem {
            let row_s = &data[(r0 + d) * lda + k0..(r0 + d) * lda + k0 + kc];
            for (chunk, &val) in chunks.iter_mut().zip(row_s.iter()) {
                chunk[d] = val;
            }
        }
        return;
    }

    for (p, chunk) in strip.as_chunks_mut::<TILE_MR>().0.iter_mut().enumerate() {
        let kp = k0 + p;
        for (d, slot) in chunk.iter_mut().enumerate() {
            *slot = if d < mr_rem { a[(r0 + d, kp)] } else { 0.0 };
        }
    }
}

/// Pack a single `mr_rem x kc` (`mr_rem <= 8`) micro-panel into `dst[..8 * kc]`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn pack_a_micro_8(
    a: MatRef<'_, f64>,
    r0: usize,
    mr_rem: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    pack_a_micro::<8>(a, r0, mr_rem, k0, kc, dst);
}

/// Pack an `mc x kc` block `a[r0..r0 + mc, k0..k0 + kc]` into contiguous `TILE_MR` micro-panels.
#[inline]
pub(crate) fn pack_a_panel_tiled<const TILE_MR: usize>(
    a: MatRef<'_, f64>,
    r0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    let mut ir = 0_usize;
    let mut strip_off = 0_usize;
    let step = TILE_MR * kc;
    while ir < mc {
        let mr_rem = (mc - ir).min(TILE_MR);
        pack_a_micro::<TILE_MR>(
            a,
            r0 + ir,
            mr_rem,
            k0,
            kc,
            &mut dst[strip_off..strip_off + step],
        );
        ir += TILE_MR;
        strip_off += step;
    }
}

/// Pack an `mc x kc` block `a[r0..r0 + mc, k0..k0 + kc]` for the active target [`MR`].
pub(crate) fn pack_a_panel(
    a: MatRef<'_, f64>,
    r0: usize,
    mc: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f64],
) {
    pack_a_panel_tiled::<MR>(a, r0, mc, k0, kc, dst);
}

/// Pack a single `kc x nr_rem` (`nr_rem <= TILE_NR`) micro-panel of
/// `b[k0..k0 + kc, c0..c0 + nr_rem]` into `dst[..TILE_NR * kc]` with zero-padded remainder lanes.
#[inline]
pub(crate) fn pack_b_micro<const TILE_NR: usize>(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    let strip = &mut dst[..TILE_NR * kc];
    if nr_rem == TILE_NR {
        if let Some((data, ldb)) = b.try_strided_row_major() {
            for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
                let row_off = (k0 + p) * ldb + c0;
                chunk.copy_from_slice(&data[row_off..row_off + TILE_NR]);
            }
            return;
        }
        if let Some((data, ldb)) = b.try_strided_col_major() {
            let cols: [&[f64]; TILE_NR] = std::array::from_fn(|d| {
                let off = (c0 + d) * ldb + k0;
                &data[off..off + kc]
            });
            for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
                for (slot, col_s) in chunk.iter_mut().zip(cols.iter()) {
                    *slot = col_s[p];
                }
            }
            return;
        }

        for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            for (d, slot) in chunk.iter_mut().enumerate() {
                *slot = b[(kp, c0 + d)];
            }
        }
        return;
    }

    if nr_rem == 0 {
        strip.fill(0.0);
        return;
    }
    if let Some((data, ldb)) = b.try_strided_row_major() {
        for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
            let row_off = (k0 + p) * ldb + c0;
            chunk[..nr_rem].copy_from_slice(&data[row_off..row_off + nr_rem]);
            chunk[nr_rem..].fill(0.0);
        }
        return;
    }
    if let Some((data, ldb)) = b.try_strided_col_major() {
        strip.fill(0.0);
        let chunks = strip.as_chunks_mut::<TILE_NR>().0;
        for d in 0..nr_rem {
            let col_s = &data[(c0 + d) * ldb + k0..(c0 + d) * ldb + k0 + kc];
            for (chunk, &val) in chunks.iter_mut().zip(col_s.iter()) {
                chunk[d] = val;
            }
        }
        return;
    }

    for (p, chunk) in strip.as_chunks_mut::<TILE_NR>().0.iter_mut().enumerate() {
        let kp = k0 + p;
        for (d, slot) in chunk.iter_mut().enumerate() {
            *slot = if d < nr_rem { b[(kp, c0 + d)] } else { 0.0 };
        }
    }
}

/// Pack a single `kc x nr_rem` (`nr_rem <= 6`) micro-panel into `dst[..6 * kc]`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn pack_b_micro_6(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    pack_b_micro::<6>(b, k0, kc, c0, nr_rem, dst);
}

/// Pack a `kc x nc` block `b[k0..k0 + kc, c0..c0 + nc]` into contiguous `TILE_NR` micro-panels.
#[inline]
pub(crate) fn pack_b_panel_tiled<const TILE_NR: usize>(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    let mut jr = 0_usize;
    let mut strip_off = 0_usize;
    let step = TILE_NR * kc;
    while jr < nc {
        let nr_rem = (nc - jr).min(TILE_NR);
        pack_b_micro::<TILE_NR>(
            b,
            k0,
            kc,
            c0 + jr,
            nr_rem,
            &mut dst[strip_off..strip_off + step],
        );
        jr += TILE_NR;
        strip_off += step;
    }
}

/// Pack a `kc x nc` block `b[k0..k0 + kc, c0..c0 + nc]` for the active target [`NR`].
pub(crate) fn pack_b_panel(
    b: MatRef<'_, f64>,
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    pack_b_panel_tiled::<NR>(b, k0, kc, c0, nc, dst);
}

/// Pack a single `kc x nr_rem` (`nr_rem <= TILE_NR`) fused weighted micro-panel multiplying
/// `weights[k0 + p] * x[k0 + p, c0..c0 + nr_rem]` on the fly into `dst[..TILE_NR * kc]`, avoiding
/// any `n x p` intermediate `wx` allocation and supporting arbitrary signed weights.
#[inline]
pub(crate) fn pack_b_weighted_micro<const TILE_NR: usize>(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    let strip = &mut dst[..TILE_NR * kc];
    let w_slice = &weights[k0..k0 + kc];

    if nr_rem == TILE_NR {
        if let Some((data, ldx)) = x.try_strided_row_major() {
            for ((p, chunk), &w) in strip
                .as_chunks_mut::<TILE_NR>()
                .0
                .iter_mut()
                .enumerate()
                .zip(w_slice.iter())
            {
                let row_off = (k0 + p) * ldx + c0;
                let row_s = &data[row_off..row_off + TILE_NR];
                for (slot, &xv) in chunk.iter_mut().zip(row_s.iter()) {
                    *slot = w * xv;
                }
            }
            return;
        }
        if let Some((data, ldx)) = x.try_strided_col_major() {
            let cols: [&[f64]; TILE_NR] = std::array::from_fn(|d| {
                let off = (c0 + d) * ldx + k0;
                &data[off..off + kc]
            });
            for ((p, chunk), &w) in strip
                .as_chunks_mut::<TILE_NR>()
                .0
                .iter_mut()
                .enumerate()
                .zip(w_slice.iter())
            {
                for (slot, col_s) in chunk.iter_mut().zip(cols.iter()) {
                    *slot = w * col_s[p];
                }
            }
            return;
        }

        for ((p, chunk), &w) in strip
            .as_chunks_mut::<TILE_NR>()
            .0
            .iter_mut()
            .enumerate()
            .zip(w_slice.iter())
        {
            let kp = k0 + p;
            for (d, slot) in chunk.iter_mut().enumerate() {
                *slot = w * x[(kp, c0 + d)];
            }
        }
        return;
    }

    if nr_rem == 0 {
        strip.fill(0.0);
        return;
    }
    if let Some((data, ldx)) = x.try_strided_row_major() {
        for ((p, chunk), &w) in strip
            .as_chunks_mut::<TILE_NR>()
            .0
            .iter_mut()
            .enumerate()
            .zip(w_slice.iter())
        {
            let row_off = (k0 + p) * ldx + c0;
            let row_s = &data[row_off..row_off + nr_rem];
            for (slot, &xv) in chunk[..nr_rem].iter_mut().zip(row_s.iter()) {
                *slot = w * xv;
            }
            chunk[nr_rem..].fill(0.0);
        }
        return;
    }
    if let Some((data, ldx)) = x.try_strided_col_major() {
        strip.fill(0.0);
        let chunks = strip.as_chunks_mut::<TILE_NR>().0;
        for d in 0..nr_rem {
            let col_s = &data[(c0 + d) * ldx + k0..(c0 + d) * ldx + k0 + kc];
            for ((chunk, &xv), &w) in chunks.iter_mut().zip(col_s.iter()).zip(w_slice.iter()) {
                chunk[d] = w * xv;
            }
        }
        return;
    }

    for ((p, chunk), &w) in strip
        .as_chunks_mut::<TILE_NR>()
        .0
        .iter_mut()
        .enumerate()
        .zip(w_slice.iter())
    {
        let kp = k0 + p;
        for (d, slot) in chunk.iter_mut().enumerate() {
            *slot = if d < nr_rem { w * x[(kp, c0 + d)] } else { 0.0 };
        }
    }
}

/// Pack a single `kc x nr_rem` (`nr_rem <= 6`) fused weighted micro-panel into `dst[..6 * kc]`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn pack_b_weighted_micro_6(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nr_rem: usize,
    dst: &mut [f64],
) {
    pack_b_weighted_micro::<6>(x, weights, k0, kc, c0, nr_rem, dst);
}

/// Pack weighted columns `weights[k0 + p] * x[k0 + p, c0..c0 + nc]` fused on the fly into
/// contiguous `TILE_NR` micro-panels inside `dst[..round_up_tile::<TILE_NR>(nc) * kc]`.
#[inline]
pub(crate) fn pack_b_weighted_panel_tiled<const TILE_NR: usize>(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    let mut jr = 0_usize;
    let mut strip_off = 0_usize;
    let step = TILE_NR * kc;
    while jr < nc {
        let nr_rem = (nc - jr).min(TILE_NR);
        pack_b_weighted_micro::<TILE_NR>(
            x,
            weights,
            k0,
            kc,
            c0 + jr,
            nr_rem,
            &mut dst[strip_off..strip_off + step],
        );
        jr += TILE_NR;
        strip_off += step;
    }
}

/// Pack weighted columns `weights[k0 + p] * x[k0 + p, c0..c0 + nc]` for the active target [`NR`].
pub(crate) fn pack_b_weighted_panel(
    x: MatRef<'_, f64>,
    weights: &[f64],
    k0: usize,
    kc: usize,
    c0: usize,
    nc: usize,
    dst: &mut [f64],
) {
    pack_b_weighted_panel_tiled::<NR>(x, weights, k0, kc, c0, nc, dst);
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Mat, MatRef};

    use super::{
        KC, MC_MIN, MR, NC_MIN, NR, blis_single_slab_scratch_elems, cache_blocking, pack_a_panel,
        pack_a_panel_tiled, pack_b_panel, pack_b_panel_tiled, pack_b_weighted_panel,
        pack_b_weighted_panel_tiled, packed_a_elems, packed_b_elems, packed_panel_elems,
        slab_scratch_elems_for,
    };
    #[cfg(not(miri))]
    use super::{MC_MAX, NC_MAX, derive_blocking, derive_blocking_for};

    #[test]
    fn cache_derived_blocking_respects_bounds_alignment_and_monotonicity() {
        let (mc, nc) = cache_blocking();
        assert_eq!(mc % (2 * MR), 0);
        assert_eq!(nc % NR, 0);
        assert!(mc <= nc);
        #[cfg(miri)]
        assert_eq!((mc, nc), (MC_MIN, NC_MIN));

        #[cfg(not(miri))]
        {
            assert!((MC_MIN..=MC_MAX).contains(&mc));
            assert!((NC_MIN..=NC_MAX).contains(&nc));

            let fallback = derive_blocking(None, None);
            assert_eq!(fallback, derive_blocking(Some(0), Some(0)));
            assert!((MC_MIN..=MC_MAX).contains(&fallback.0));
            assert!((NC_MIN..=NC_MAX).contains(&fallback.1));
            assert_eq!(fallback.0 % (2 * MR), 0);
            assert_eq!(fallback.1 % NR, 0);

            // Monotonic with cache sizes and clamped cleanly across all ISA (MR, NR) geometries.
            for &(t_mr, t_nr, mid_nc) in &[(4, 4, 1024), (8, 4, 1024), (8, 6, 1020), (16, 6, 1020)]
            {
                let tiny = derive_blocking_for(t_mr, t_nr, Some(64 * 1024), Some(1024 * 1024));
                let small_l2 =
                    derive_blocking_for(t_mr, t_nr, Some(256 * 1024), Some(4 * 1024 * 1024));
                let mid = derive_blocking_for(t_mr, t_nr, Some(512 * 1024), Some(8 * 1024 * 1024));
                let large =
                    derive_blocking_for(t_mr, t_nr, Some(4 * 1024 * 1024), Some(64 * 1024 * 1024));
                assert_eq!(tiny, (MC_MIN, NC_MIN));
                assert!(tiny.0 <= small_l2.0 && small_l2.0 <= mid.0 && mid.0 <= large.0);
                assert!(tiny.1 <= small_l2.1 && small_l2.1 <= mid.1 && mid.1 <= large.1);
                assert_eq!(large, (MC_MAX, NC_MAX));
                assert_eq!(mid, (128, mid_nc));
                assert_eq!(mid.0 % (2 * t_mr), 0);
                assert_eq!(mid.1 % t_nr, 0);
            }
        }
    }

    #[test]
    fn scratch_stride_keeps_every_slab_cache_line_aligned() {
        let (mc_cap, nc_cap) = cache_blocking();
        for (m, n, k) in [(23, 17, 21), (257, 131, 17), (1024, 1024, 257)] {
            let raw =
                packed_a_elems(m.min(mc_cap), k.min(KC)) + packed_b_elems(n.min(nc_cap), k.min(KC));
            let stride = blis_single_slab_scratch_elems(m, n, k);
            assert_eq!(stride % 8, 0);
            assert!((raw..raw + 8).contains(&stride));
        }
    }

    #[test]
    fn weighted_gram_ignores_unused_single_row_stride() {
        let x = MatRef::from_strided_slice(&[1.; 7], 1, 7, usize::MAX, 1).unwrap();
        let mut out = Mat::zeros(7, 7);
        crate::blas3::gram_xtwx_into(
            out.as_mut(),
            x,
            &[1.],
            linearspan_core::Par::Seq,
            &mut linearspan_core::Workspace::new(),
        )
        .unwrap();
        for i in 0..7 {
            for j in 0..7 {
                assert_eq!(out[(i, j)].to_bits(), 1.0_f64.to_bits());
            }
        }
    }

    #[test]
    fn pack_a_and_b_panels_match_exact_elements_and_zero_pad_across_all_layouts() {
        let (full_m, full_k, full_n) = (23, 19, 21);
        let a_cm = Mat::from_fn(full_m, full_k, |i, j| ((i * 7 + j * 3) as f64) * 0.25 - 2.0);
        let a_rm = a_cm.to_row_major();
        let a_t = a_cm.as_ref().transpose().to_owned_mat();

        // Non-unit strided view (`row_stride = 2, col_stride = 2 * full_m`) to cover fallback.
        let mut a_strided_buf = vec![0.0_f64; 2 * full_m * 2 * full_k];
        for j in 0..full_k {
            for i in 0..full_m {
                a_strided_buf[i * 2 + j * (2 * full_m)] = a_cm[(i, j)];
            }
        }
        let a_strided =
            MatRef::from_strided_slice(&a_strided_buf, full_m, full_k, 2, 2 * full_m).unwrap();

        let (r0, mc, k0, kc) = (2, 19, 3, 13);
        let mut buf_a = vec![f64::NAN; packed_a_elems(mc, kc)];
        for av in [
            a_cm.as_ref(),
            a_rm.as_ref(),
            a_t.as_ref().transpose(),
            a_strided,
        ] {
            buf_a.fill(f64::NAN);
            pack_a_panel(av, r0, mc, k0, kc, &mut buf_a);
            let num_strips = mc.div_ceil(MR);
            for s in 0..num_strips {
                for p in 0..kc {
                    for d in 0..MR {
                        let got = buf_a[(s * kc + p) * MR + d];
                        let lr = s * MR + d;
                        let want = if lr < mc {
                            a_cm[(r0 + lr, k0 + p)]
                        } else {
                            0.0
                        };
                        assert_eq!(got.to_bits(), want.to_bits());
                    }
                }
            }
        }

        let b_cm = Mat::from_fn(full_k, full_n, |i, j| {
            ((i * 5 + j * 11) as f64) * 0.125 - 1.5
        });
        let b_rm = b_cm.to_row_major();
        let b_t = b_cm.as_ref().transpose().to_owned_mat();
        let mut b_strided_buf = vec![0.0_f64; 2 * full_k * 2 * full_n];
        for j in 0..full_n {
            for i in 0..full_k {
                b_strided_buf[i * 2 + j * (2 * full_k)] = b_cm[(i, j)];
            }
        }
        let b_strided =
            MatRef::from_strided_slice(&b_strided_buf, full_k, full_n, 2, 2 * full_k).unwrap();

        let (c0, nc) = (2, 16);
        let weights: Vec<f64> = (0..full_k).map(|k| (k as f64) * 0.5 - 4.25).collect();
        let mut buf_b = vec![f64::NAN; packed_b_elems(nc, kc)];
        let mut buf_bw = vec![f64::NAN; packed_b_elems(nc, kc)];

        for bv in [
            b_cm.as_ref(),
            b_rm.as_ref(),
            b_t.as_ref().transpose(),
            b_strided,
        ] {
            buf_b.fill(f64::NAN);
            pack_b_panel(bv, k0, kc, c0, nc, &mut buf_b);
            buf_bw.fill(f64::NAN);
            pack_b_weighted_panel(bv, &weights, k0, kc, c0, nc, &mut buf_bw);

            let num_strips = nc.div_ceil(NR);
            for s in 0..num_strips {
                for p in 0..kc {
                    let w = weights[k0 + p];
                    for d in 0..NR {
                        let got = buf_b[(s * kc + p) * NR + d];
                        let got_w = buf_bw[(s * kc + p) * NR + d];
                        let lc = s * NR + d;
                        let (want, want_w) = if lc < nc {
                            let val = b_cm[(k0 + p, c0 + lc)];
                            (val, w * val)
                        } else {
                            (0.0, 0.0)
                        };
                        assert_eq!(got.to_bits(), want.to_bits());
                        assert_eq!(got_w.to_bits(), want_w.to_bits());
                    }
                }
            }
        }

        let (mc_cap, nc_cap) = cache_blocking();
        assert_eq!(blis_single_slab_scratch_elems(0, 10, 10), 0);
        assert_eq!(
            blis_single_slab_scratch_elems(19, 16, 13),
            (packed_a_elems(19.min(mc_cap), 13.min(KC))
                + packed_b_elems(16.min(nc_cap), 13.min(KC)))
            .next_multiple_of(8)
        );

        // Verify parameterized `(TILE_MR, TILE_NR)` packing across `(8, 4)` (NEON), `(8, 6)` (AVX2),
        // and `(4, 4)` (scalar) geometries on strided and transposed views.
        fn verify_geometry<const TMR: usize, const TNR: usize>(
            a_cm: &Mat<f64>,
            b_cm: &Mat<f64>,
            weights: &[f64],
        ) {
            let (r0, mc, k0, kc, c0, nc) = (1, 17, 2, 11, 1, 15);
            let mut pa = vec![f64::NAN; packed_panel_elems::<TMR>(mc, kc)];
            let mut pb = vec![f64::NAN; packed_panel_elems::<TNR>(nc, kc)];
            let mut pbw = vec![f64::NAN; packed_panel_elems::<TNR>(nc, kc)];
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();
            for av in [a_cm.as_ref(), a_rm.as_ref()] {
                pa.fill(f64::NAN);
                pack_a_panel_tiled::<TMR>(av, r0, mc, k0, kc, &mut pa);
                for s in 0..mc.div_ceil(TMR) {
                    for p in 0..kc {
                        for d in 0..TMR {
                            let lr = s * TMR + d;
                            let want = if lr < mc {
                                a_cm[(r0 + lr, k0 + p)]
                            } else {
                                0.0
                            };
                            assert_eq!(pa[(s * kc + p) * TMR + d].to_bits(), want.to_bits());
                        }
                    }
                }
            }
            for bv in [b_cm.as_ref(), b_rm.as_ref()] {
                pb.fill(f64::NAN);
                pbw.fill(f64::NAN);
                pack_b_panel_tiled::<TNR>(bv, k0, kc, c0, nc, &mut pb);
                pack_b_weighted_panel_tiled::<TNR>(bv, weights, k0, kc, c0, nc, &mut pbw);
                for s in 0..nc.div_ceil(TNR) {
                    for p in 0..kc {
                        let w = weights[k0 + p];
                        for d in 0..TNR {
                            let lc = s * TNR + d;
                            let (want, want_w) = if lc < nc {
                                let v = b_cm[(k0 + p, c0 + lc)];
                                (v, w * v)
                            } else {
                                (0.0, 0.0)
                            };
                            assert_eq!(pb[(s * kc + p) * TNR + d].to_bits(), want.to_bits());
                            assert_eq!(pbw[(s * kc + p) * TNR + d].to_bits(), want_w.to_bits());
                        }
                    }
                }
            }
            let scratch = slab_scratch_elems_for(TMR, TNR, 128, 384, mc, nc, kc);
            assert_eq!(scratch % 8, 0);
            assert_eq!(scratch, (pa.len() + pb.len()).next_multiple_of(8));
        }

        verify_geometry::<4, 4>(&a_cm, &b_cm, &weights);
        verify_geometry::<8, 4>(&a_cm, &b_cm, &weights);
        verify_geometry::<8, 6>(&a_cm, &b_cm, &weights);
        verify_geometry::<16, 6>(&a_cm, &b_cm, &weights);
    }
}
