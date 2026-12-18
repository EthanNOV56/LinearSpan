//! Solve several independent columns with the same scalar recurrence per lane.
//! A strip of four diagonal panels fits the original 8 KiB stack budget.
use super::trsm::TRSM_NB;
use crate::blas1::with_fma;
use linearspan_core::{Error, MatMut, Result};

// Duplicate the last active column only in private lanes of a short strip.
#[inline(always)]
pub(super) fn load<const WIDTH: usize>(
    tile: &mut [[f64; WIDTH]],
    data: &[f64],
    stride: usize,
    cols: usize,
) {
    let n = tile.len();
    let cols: [&[f64]; WIDTH] = std::array::from_fn(|j| {
        let base = j.min(cols - 1) * stride;
        &data[base..base + n]
    });
    for (i, row) in tile.iter_mut().enumerate() {
        *row = std::array::from_fn(|j| cols[j][i]);
    }
}

#[inline(always)]
fn store<const WIDTH: usize>(
    tile: &[[f64; WIDTH]],
    b: &mut MatMut<'_, f64>,
    start: usize,
    cols: usize,
) -> Result<()> {
    for j in 0..cols {
        let out = b
            .col_slice_mut(0, start + j, tile.len())
            .ok_or_else(|| Error::InvalidInput {
                detail: "expected contiguous TRSM columns".to_owned(),
            })?;
        for (x, row) in out.iter_mut().zip(tile) {
            *x = row[j];
        }
    }
    Ok(())
}

#[inline(always)]
fn step<const W: usize, const K: usize>(tile: &mut [[f64; W]; 4], col: &[f64]) {
    let diag = col[0];
    for x in &mut tile[K] {
        *x /= diag;
    }
    for k in K + 1..4 {
        let c = col[k - K];
        for j in 0..W {
            let x = tile[K][j];
            tile[k][j] = masked(x, c, tile[k][j]);
        }
    }
}

#[inline(always)]
fn forward<const W: usize>(l: &[f64], ld: usize, b: &mut [[f64; W]]) {
    // A common zero prefix has no trailing AXPY updates. Still divide
    // these rows by the original diagonal to preserve the sign of zero.
    let mut first = 0;
    for (i, row) in b.iter_mut().enumerate() {
        if row.iter().fold(false, |z, &x| z | (x != 0.)) {
            break;
        }
        for x in row {
            *x /= l[i * (ld + 1)];
        }
        first += 1;
    }
    if first == b.len() {
        return;
    }
    let b = &mut b[first..];
    let l = &l[first * (ld + 1)..];
    let n = b.len();
    // Solve the fringe first so the remaining tiles have four rows.
    let lead = n % 4;
    for i in 0..lead {
        for a in &mut b[i] {
            *a /= l[i * ld + i];
        }
        for k in i + 1..lead {
            for j in 0..W {
                let x = b[i][j];
                if x != 0. {
                    b[k][j] = (-x).mul_add(l[i * ld + k], b[k][j]);
                }
            }
        }
    }
    for i in (lead..n).step_by(4) {
        let (prev, rest) = b.split_at_mut(i);
        let mut tile = rest.as_chunks::<4>().0[0];
        for (p, row) in prev.iter().enumerate() {
            if row.iter().fold(true, |z, &v| z & (v != 0.)) {
                let col = &l[p * ld + i..p * ld + i + 4];
                for k in 0..4 {
                    for j in 0..W {
                        tile[k][j] = (-row[j]).mul_add(col[k], tile[k][j]);
                    }
                }
                continue;
            }
            let col = &l[p * ld + i..p * ld + i + 4];
            for k in 0..4 {
                for j in 0..W {
                    let x = row[j];
                    tile[k][j] = masked(x, col[k], tile[k][j]);
                }
            }
        }
        let d = i * ld + i;
        step::<W, 0>(&mut tile, &l[d..]);
        step::<W, 1>(&mut tile, &l[d + (ld + 1)..]);
        step::<W, 2>(&mut tile, &l[d + 2 * (ld + 1)..]);
        step::<W, 3>(&mut tile, &l[d + 3 * (ld + 1)..]);
        rest.as_chunks_mut::<4>().0[0] = tile;
    }
}

// Match trsv_upper_validated's four-way dot, including the independent
// remainder and exact pairing of the final additions.
#[inline(always)]
fn backward<const W: usize>(l: &[f64], ld: usize, b: &mut [[f64; W]]) {
    let n = b.len();
    for i in (0..n).rev() {
        let (head, rest) = b.split_at_mut(i + 1);
        let coeff = &l[i * ld + i..i * ld + n];
        let x = &mut head[i];
        let mut sums = [[0.; W]; 4];
        let (blocks, tail) = rest.as_chunks::<4>();
        let (ls, rs) = coeff[1..].as_chunks::<4>();
        for (block, cs) in blocks.iter().zip(ls) {
            for t in 0..4 {
                for j in 0..W {
                    sums[t][j] = cs[t].mul_add(block[t][j], sums[t][j]);
                }
            }
        }
        let mut rem = [0.; W];
        for (row, c) in tail.iter().zip(rs) {
            for j in 0..W {
                rem[j] = c.mul_add(row[j], rem[j]);
            }
        }
        for j in 0..W {
            let sum = ((sums[0][j] + sums[1][j]) + (sums[2][j] + sums[3][j])) + rem[j];
            x[j] = (x[j] - sum) / coeff[0];
        }
    }
}

// Preserve the original GEMM boundary. The product starts at zero and
// is subtracted once, after all TRSM_NB increasing-order terms.
#[inline(always)]
fn adjust<const W: usize, const UPPER: bool>(
    l: &[f64],
    ld: usize,
    solved: &[[f64; W]],
    target: &mut [[f64; W]],
) {
    let n = target.len();
    for (g, dst) in target.chunks_mut(4).enumerate() {
        let rows: [usize; 4] = std::array::from_fn(|r| (g * 4 + r).min(n - 1));
        let mut sums = [[0.; W]; 4];
        for (p, x) in solved.iter().enumerate() {
            for r in 0..4 {
                let c = if UPPER {
                    l[rows[r] * ld + p]
                } else {
                    l[p * ld + rows[r]]
                };
                for j in 0..W {
                    sums[r][j] = c.mul_add(x[j], sums[r][j]);
                }
            }
        }
        for (row, sum) in dst.iter_mut().zip(sums) {
            for j in 0..W {
                row[j] = (-1.0_f64).mul_add(sum[j], row[j]);
            }
        }
    }
}

#[inline(always)]
fn blocked<const W: usize, const UPPER: bool>(l: &[f64], ld: usize, mut b: &mut [[f64; W]]) {
    let mut start = 0;
    loop {
        let n = b.len();
        let k = n.min(TRSM_NB);
        if UPPER {
            let i = n - k;
            let (rest, now) = b.split_at_mut(i);
            backward(&l[i * (ld + 1)..], ld, now);
            if i == 0 {
                break;
            }
            adjust::<W, UPPER>(&l[i..], ld, now, rest);
            b = rest;
        } else {
            let (now, rest) = b.split_at_mut(k);
            forward(&l[start * (ld + 1)..], ld, now);
            if rest.is_empty() {
                break;
            }
            adjust::<W, UPPER>(&l[start * (ld + 1) + k..], ld, now, rest);
            b = rest;
            start += k;
        }
    }
}

#[inline(always)]
fn inner<const W: usize, const LOWER: bool, const UPPER: bool>(
    l: &[f64],
    ld: usize,
    b: &mut MatMut<'_, f64>,
    j: usize,
    cols: usize,
    buf: &mut [f64],
) -> Result<bool> {
    let n = b.nrows();
    let tile = &mut buf.as_chunks_mut::<W>().0[..n];
    let stride = b.col_stride();
    let data = b.as_ref().as_storage_slice();
    load(tile, &data[j * stride..], stride, cols);
    if LOWER {
        blocked::<W, false>(l, ld, tile);
    }
    if UPPER {
        blocked::<W, true>(l, ld, tile);
    }
    // Any non-finite lane is replayed through the original column
    // kernel before this strip is stored, preserving NaN payloads.
    if !tile
        .as_flattened()
        .iter()
        .fold(true, |ok, v| ok & v.is_finite())
    {
        return Ok(false);
    }
    store(tile, b, j, cols)?;
    Ok(true)
}

pub(super) fn solve<const LOWER: bool, const UPPER: bool>(
    l: &[f64],
    ld: usize,
    mut b: MatMut<'_, f64>,
) -> Result<usize> {
    with_fma(
        #[inline(always)]
        || {
            #[repr(align(64))]
            struct Pack<const N: usize>([f64; N]);
            // Clear only the capacity needed for up to two or four panels.
            let (mut short, mut long);
            let buf = if b.nrows() <= 2 * TRSM_NB {
                short = Pack([0.; 16 * TRSM_NB]);
                short.0.as_mut_slice()
            } else {
                long = Pack([0.; 32 * TRSM_NB]);
                long.0.as_mut_slice()
            };
            let width = b.ncols();
            for j in (0..width).step_by(8) {
                let cols = (width - j).min(8);
                let ok = if cols <= 4 {
                    inner::<4, LOWER, UPPER>(l, ld, &mut b, j, cols, buf)?
                } else {
                    inner::<8, LOWER, UPPER>(l, ld, &mut b, j, cols, buf)?
                };
                if !ok {
                    return Ok(j);
                }
            }
            Ok(width)
        },
    )
}

// A zero coefficient suppresses the whole AXPY, even for signed zeros
// or a non-finite entry below the diagonal. Select unchanged bits then.
#[inline(always)]
fn masked(x: f64, c: f64, y: f64) -> f64 {
    let mask = u64::MAX.wrapping_mul(u64::from(x == 0.));
    let z = (-x).mul_add(c, y);
    f64::from_bits((mask & y.to_bits()) | (!mask & z.to_bits()))
}
