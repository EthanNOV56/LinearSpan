//! Check both compact factors before streaming output tiles.
//! All functions are called after runtime AVX2 and FMA detection.
#![forbid(unsafe_code)]

use super::packing::{MR, NR};
use super::x86_avx2::{overwrite_columns, stream_tile};
use super::x86_avx2_blas12::ordinary_strips;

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

/// Decline wide or non-finite operands before writing any output.
#[target_feature(enable = "avx2,fma")]
pub(super) fn checked_stream(
    c: &mut [f64],
    lhs: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> bool {
    if !ordinary_strips([lhs, b]) {
        return false;
    }
    match lhs.as_ptr().addr() % 32 {
        0 => stream::<0>(c, lhs, b, m, n, k),
        16 => stream::<2>(c, lhs, b, m, n, k),
        8 => stream::<3>(c, lhs, b, m, n, k),
        24 => stream::<1>(c, lhs, b, m, n, k),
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
fn stream<const HEAD: usize>(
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
    let rest = &b[count * NR * k..];
    let (full, tail) = c.split_at_mut(count * NR * m);
    for (j, all) in full.chunks_exact_mut(NR * m).enumerate() {
        if HEAD != 0 {
            let edge = stream_tile::<true>(original, step, columns(j), joined::<HEAD>).to_cols();
            for (dst, col) in all.chunks_exact_mut(m).zip(edge) {
                dst[..HEAD].copy_from_slice(&col[..HEAD]);
                dst[m - MR + HEAD..].copy_from_slice(&col[HEAD..]);
            }
        }
        let out = all[HEAD..].as_chunks_mut::<MR>().0;
        overwrite_six::<HEAD>(a, columns(j), out, step, k);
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
    step: usize,
    k: usize,
) {
    let cols = cols.map(|x| &x[..k]);
    for i in 0..step - usize::from(HEAD != 0) {
        let result = stream_tile::<true>(a, step, cols, |col| col[i]).to_cols();
        for (q, col) in result.iter().enumerate() {
            out[q * step + i] = *col;
        }
    }
}
