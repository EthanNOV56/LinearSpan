//! Check both factors through a subset of the requested output tiles.
//! All functions are called after runtime AVX2 and FMA detection.
#![forbid(unsafe_code)]

use super::packing::{MC, MR, NR};
use super::x86_avx2::{overwrite_columns, stream_tile};
use super::x86_avx2_blas12::finite_strips;

/// With 16-row strips, 12 accumulators leave room for three broadcasts and one A vector.
#[derive(Clone, Copy)]
pub(super) struct StripPanel {
    pub(super) rows: usize,
    pub(super) depth: usize,
    pub(super) lda: usize,
    pub(super) ldb: usize,
    pub(super) ldc: usize,
    pub(super) wide: bool,
    pub(super) serial: bool,
}

type Tile = [[f64; MR]; NR];

/// Each full group of B columns uses a different block of A rows until
/// all rows have been visited. A nonfinite input cannot yield a finite
/// ordered dot product, including infinity times zero. Check any trailing
/// B columns directly. If a staged tile overflows on finite inputs,
/// leave C unchanged for the regular validator and kernel to recompute.
#[target_feature(enable = "avx2,fma")]
pub(super) fn checked_stream(
    c: &mut [f64],
    lhs: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    match lhs.as_ptr().addr() % 32 {
        0 => staged::<0>(c, lhs, b, m, n, k),
        16 => staged::<2>(c, lhs, b, m, n, k),
        8 => staged::<3>(c, lhs, b, m, n, k),
        24 => staged::<1>(c, lhs, b, m, n, k),
        _ => false,
    }
}

// Join the prefix of each column and its final MR - HEAD entries.
// Only this edge tile needs a noncontiguous load. All other tiles
// start at lhs[HEAD] plus an integral number of MR-row blocks.
#[inline(always)]
fn joined<const HEAD: usize>(col: &[[f64; MR]]) -> [f64; MR] {
    let mut lane = col[col.len() - 1];
    lane[..HEAD].copy_from_slice(&col[0][..HEAD]);
    lane
}

#[target_feature(enable = "avx2,fma")]
fn staged<const HEAD: usize>(
    c: &mut [f64],
    lhs: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    let original = lhs.as_chunks::<MR>().0;
    // The final shortened column still has step - 1 full tiles.
    let a = lhs[HEAD..].as_chunks::<MR>().0;
    let count = n / NR;
    let step = m / MR;
    let columns = |j: usize| std::array::from_fn(|q| &b[(j * NR + q) * k..][..k]);
    // count >= step, so group j covers all rows by cycling j % step.
    // The stack holds at most floor(2*MC/NR) tiles for this single KC.
    let mut tiles = [[[0.; MR]; NR]; 2 * MC / NR];
    let tiles = &mut tiles[..count];
    for (j, tile) in tiles.iter_mut().enumerate() {
        let i = j % step;
        *tile = if HEAD != 0 && i + 1 == step {
            stream_tile::<false>(original, step, columns(j), joined::<HEAD>)
        } else {
            stream_tile::<false>(a, step, columns(j), |col| col[i])
        }
        .to_cols();
    }
    let rest = &b[count * NR * k..];
    if !finite_strips([tiles.as_flattened().as_flattened(), rest]) {
        return false;
    }
    let (full, tail) = c.split_at_mut(count * NR * m);
    for (j, all) in full.chunks_exact_mut(NR * m).enumerate() {
        if HEAD != 0 {
            let edge = if j % step + 1 == step {
                tiles[j]
            } else {
                stream_tile::<true>(original, step, columns(j), joined::<HEAD>).to_cols()
            };
            for (dst, col) in all.chunks_exact_mut(m).zip(edge) {
                dst[..HEAD].copy_from_slice(&col[..HEAD]);
                dst[m - MR + HEAD..].copy_from_slice(&col[HEAD..]);
            }
        }
        let out = all[HEAD..].as_chunks_mut::<MR>().0;
        overwrite_six::<HEAD>(a, columns(j), out, j, step, tiles, k);
    }
    if !tail.is_empty() {
        let panel = StripPanel {
            rows: m,
            depth: k,
            lda: m,
            ldb: k,
            ldc: m,
            wide: false,
            serial: true,
        };
        overwrite_columns::<false, false, false, true>(lhs, rest, tail, panel, true, 0);
    }
    true
}

/// Keep six column pointers outside the inner FMA loop.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn overwrite_six<const HEAD: usize>(
    a: &[[f64; MR]],
    cols: [&[f64]; NR],
    out: &mut [[f64; MR]],
    j: usize,
    step: usize,
    tiles: &[Tile],
    k: usize,
) {
    let cols = cols.map(|x| &x[..k]);
    for i in 0..step - usize::from(HEAD != 0) {
        let result = if i == j % step {
            tiles[j]
        } else {
            stream_tile::<true>(a, step, cols, |col| col[i]).to_cols()
        };
        for (q, col) in result.iter().enumerate() {
            out[q * step + i] = *col;
        }
    }
}

/// A nonfinite factor propagates through its entire output row or column.
/// For a single eight-row strip, alternate four-row halves across the
/// leading columns. Inspect both halves when there is only one column.
/// Add these entries and the remaining B columns. A nonfinite term
/// cannot yield a finite sum. Any overflow triggers a full input scan.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn finite_product_strip<const R: usize, const W: usize>(
    tile: &[[f64; MR]],
    rest: &[f64],
) -> bool {
    const { assert!(W > 0 && W <= 4) };
    debug_assert_eq!(tile.len(), R * W);
    if R != 1 {
        return finite_strips([tile.as_flattened(), rest]);
    }
    let v = tile.as_flattened().as_chunks::<4>().0;
    let check = match W {
        4 => [v[1], v[2], v[5], v[6]],
        3 => [v[1], v[2], v[3], v[4]],
        2 => [v[1], v[2], [0.; 4], [0.; 4]],
        _ => [v[0], v[1], [0.; 4], [0.; 4]],
    };
    use super::x86_avx2_direct::loadu_pd4;
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castpd_si256, _mm256_sub_pd, _mm256_testz_si256,
    };
    let mut sums = std::array::from_fn::<_, 4, _>(|i| loadu_pd4(&check[i]));
    let (blocks, tail) = rest.as_chunks::<16>();
    for block in blocks {
        for (v, y) in sums.iter_mut().zip(block.as_chunks::<4>().0) {
            *v = _mm256_add_pd(*v, loadu_pd4(y));
        }
    }
    // The first W columns leave a multiple of four columns of B.
    debug_assert!(tail.len().is_multiple_of(4));
    for (v, y) in sums.iter_mut().zip(tail.as_chunks::<4>().0) {
        *v = _mm256_add_pd(*v, loadu_pd4(y));
    }
    let s = _mm256_add_pd(
        _mm256_add_pd(sums[0], sums[1]),
        _mm256_add_pd(sums[2], sums[3]),
    );
    // Subtraction from itself yields zero for finite lanes and NaN otherwise.
    let bits = _mm256_castpd_si256(_mm256_sub_pd(s, s));
    _mm256_testz_si256(bits, bits) != 0
}
