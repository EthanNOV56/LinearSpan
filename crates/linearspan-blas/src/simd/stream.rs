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
    let a = lhs.as_chunks::<MR>().0;
    let count = n / NR;
    let step = m / MR;
    let columns = |j: usize| std::array::from_fn(|q| &b[(j * NR + q) * k..][..k]);
    // count >= step, so group j covers all rows by cycling j % step.
    // The stack holds at most floor(2*MC/NR) tiles for this single KC.
    let mut tiles = [[[0.; MR]; NR]; 2 * MC / NR];
    let tiles = &mut tiles[..count];
    for (j, tile) in tiles.iter_mut().enumerate() {
        *tile = stream_tile::<false>(a, step, columns(j), j % step).to_cols();
    }
    let rest = &b[count * NR * k..];
    if !finite_strips([tiles.as_flattened().as_flattened(), rest]) {
        return false;
    }
    let (full, tail) = c.split_at_mut(count * NR * m);
    for (j, all) in full.chunks_exact_mut(NR * m).enumerate() {
        let out = all.as_chunks_mut::<MR>().0;
        overwrite_six(a, columns(j), out, j, step, tiles, k);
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
fn overwrite_six(
    a: &[[f64; MR]],
    cols: [&[f64]; NR],
    out: &mut [[f64; MR]],
    j: usize,
    step: usize,
    tiles: &[Tile],
    k: usize,
) {
    let cols = cols.map(|x| &x[..k]);
    for i in 0..step {
        let result = if i == j % step {
            tiles[j]
        } else {
            stream_tile::<true>(a, step, cols, i).to_cols()
        };
        for (q, col) in result.iter().enumerate() {
            out[q * step + i] = *col;
        }
    }
}
