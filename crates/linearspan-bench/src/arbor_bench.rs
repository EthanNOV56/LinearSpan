//! Sequential ArborSum contract workloads, with reusable output storage.
//! All inputs are deterministic. Synthetic shapes are not downstream timings.

use linearspan::{CsrView, Float, MatMut, MatRef, blas, sparse};
use std::hint::black_box;

use crate::{
    arbor_reference::{self, Scores, Tile},
    bench::{Baseline, Table},
    timing::pair,
};

pub(crate) fn run(table: Table) -> Result<(), String> {
    table.header("Regime 5: ArborSum caller contracts (sequential, reuse)");
    for (rows, cols, pad, inner) in [(128, 32, 0, 64), (1027, 67, 5, 4)] {
        let shape = Tile {
            rows,
            cols,
            ld: rows + pad,
            stride: cols + pad,
        };
        let mut storage = vec![f32::NAN; 1 + shape.ld * cols];
        let src = &mut storage[1..];
        for (j, col) in src.chunks_exact_mut(shape.ld).enumerate() {
            for (i, x) in col[..rows].iter_mut().enumerate() {
                *x = match (i * cols + j) % 251 {
                    0 => f32::from_bits(0x7fc0_1234),
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.,
                    4 => f32::from_bits(1),
                    _ => value(i * cols + j),
                };
            }
        }
        let suffix = if pad == 0 { "packed" } else { "padded" };
        let label = format!("Arbor tile {rows}x{cols} {suffix}");
        tile(
            table,
            &format!("{label} f32"),
            inner,
            shape,
            src,
            f32::to_bits,
            blas::transpose_tile_col_to_row,
        )?;
        tile(
            table,
            &format!("{label} f32->f64"),
            inner,
            shape,
            src,
            // Widening may canonicalize NaNs. The same-width copy above
            // checks the complete source payload.
            |x| {
                if x.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    x.to_bits()
                }
            },
            blas::transpose_tile_col_to_row_widening,
        )?;
    }
    for (n, inner) in [(31, 4096), (4099, 32)] {
        dot(table, n, inner)?;
    }
    scoring(table)
}

// Dyadic values keep the small products and every partial sum exactly
// representable in f64, independent of the number of reduction lanes.
fn value(i: usize) -> f32 {
    ((i * 73 + 19) % 257) as f32 / 64. - 2.
}

fn check<T: Copy, B: Eq>(
    label: &str,
    actual: &[T],
    expected: &[T],
    bits: fn(T) -> B,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!("{label}: length mismatch"));
    }
    if let Some(i) = actual
        .iter()
        .zip(expected)
        .position(|(&x, &y)| bits(x) != bits(y))
    {
        return Err(format!("{label}: bit mismatch at storage offset {i}"));
    }
    Ok(())
}

// Guard both ends and compare the entire backing allocation, including
// padding after the last row. Both timed closures start with raw slices.
fn buffers<T: Copy, B: Eq>(
    table: Table,
    label: &str,
    inner: usize,
    expected: &[T],
    bits: fn(T) -> B,
    ls: impl Fn(&mut [T]) -> Result<(), String>,
    reference: impl Fn(&mut [T]) -> Result<(), String>,
) -> Result<(), String> {
    let mut a = vec![expected[0]; expected.len()];
    let mut b = a.clone();
    let end = expected.len() - 1;
    ls(&mut a[1..end])?;
    reference(&mut b[1..end])?;
    check(label, &a, expected, bits)?;
    check(label, &b, expected, bits)?;
    let (left, right) = pair(
        2,
        9,
        inner,
        || {
            ls(black_box(&mut a[1..end]))?;
            black_box(&a);
            Ok(())
        },
        || {
            reference(black_box(&mut b[1..end]))?;
            black_box(&b);
            Ok(())
        },
    )?;
    check(label, &a, expected, bits)?;
    check(label, &b, expected, bits)?;
    table.comparison(label, left, right, None, Baseline::Arbor);
    Ok(())
}

fn tile<T: Float + From<f32>, B: Eq>(
    table: Table,
    label: &str,
    inner: usize,
    shape: Tile,
    src: &[f32],
    bits: fn(T) -> B,
    kernel: impl Fn(MatRef<'_, f32>, MatMut<'_, T>) -> linearspan::Result<()>,
) -> Result<(), String> {
    let Tile {
        rows,
        cols,
        ld,
        stride,
    } = shape;
    let mut expected = vec![T::from(77.); rows * stride + 2];
    for i in 0..rows {
        for j in 0..cols {
            expected[1 + i * stride + j] = T::from(src[j * ld + i]);
        }
    }
    buffers(
        table,
        label,
        inner,
        &expected,
        bits,
        |out| {
            let a = MatRef::from_strided_slice(black_box(src), rows, cols, 1, ld)
                .map_err(|e| e.to_string())?;
            let b = MatMut::from_strided_slice_mut(out, rows, cols, stride, 1)
                .map_err(|e| e.to_string())?;
            kernel(a, b).map_err(|e| e.to_string())
        },
        |out| shape.copy(black_box(src), out),
    )
}

fn dot(table: Table, n: usize, inner: usize) -> Result<(), String> {
    let a: Vec<_> = (0..=n).map(value).collect();
    let b: Vec<_> = (0..=n).map(|i| value(7 * i + 3)).collect();
    let (x, y) = (&a[1..], &b[1..]);
    let expected: f64 = x
        .iter()
        .zip(y)
        .map(|(&u, &v)| f64::from(u) * f64::from(v))
        .sum();
    let ls = || blas::dot_f32(black_box(x), black_box(y)).map_err(|e| e.to_string());
    let reference = || arbor_reference::dot(black_box(x), black_box(y));
    if ls()?.to_bits() != expected.to_bits() || reference()?.to_bits() != expected.to_bits() {
        return Err(format!("widening dot mismatch at n={n}"));
    }
    let (left, right) = pair(
        2,
        9,
        inner,
        || {
            black_box(ls()?);
            Ok(())
        },
        || {
            black_box(reference()?);
            Ok(())
        },
    )?;
    table.comparison(
        &format!("Arbor dot_f32 n={n}"),
        left,
        right,
        None,
        Baseline::Arbor,
    );
    Ok(())
}

fn scoring(table: Table) -> Result<(), String> {
    let (m, p, n) = (4099, 257, 7);
    // One sorted feature per occupied 16-column band. Every 13th row
    // is empty. Keep the nonzero pointer base of a borrowed batch.
    let mut ptr = vec![14];
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..m {
        for k in 0..i % 13 {
            cols.push((k * 16 + (7 * i + k) % 16) as u32);
            vals.push(value(17 * i + k));
        }
        ptr.push(14 + cols.len());
    }
    let a = CsrView::new(m, p, &ptr, &cols, &vals).map_err(|e| e.to_string())?;
    for padded in [false, true] {
        let layout = Scores { outputs: n, padded };
        let stride = layout.stride()?;
        let mut w = vec![0.; p * n];
        for k in 0..p {
            for j in 0..n {
                w[if padded { j * p + k } else { k * n + j }] = f64::from(value(k * n + j));
            }
        }
        let mut expected = vec![f64::from_bits(0x7ff8_0000_0000_1234); 2 + m * stride];
        for i in 0..m {
            let (indices, entries) = a.row_entries(i).ok_or("missing CSR row")?;
            for j in 0..n {
                expected[1 + i * stride + j] = indices
                    .iter()
                    .zip(entries)
                    .map(|(&k, &v)| f64::from(v) * f64::from(value(k as usize * n + j)))
                    .fold(0., |sum, product| sum + product);
            }
        }
        let kind = if padded { "strided" } else { "packed" };
        buffers(
            table,
            &format!("Arbor CSR {m}x{p}x{n} {kind}"),
            2,
            &expected,
            f64::to_bits,
            |out| {
                let (a, w) = (black_box(a), black_box(w.as_slice()));
                if padded {
                    let b = MatRef::from_col_major_slice(w, p, n).map_err(|e| e.to_string())?;
                    let c = MatMut::from_strided_slice_mut(out, m, n, stride, 1)
                        .map_err(|e| e.to_string())?;
                    sparse::spmm_csr_view_into(a, b, c)
                } else {
                    sparse::spmm_csr_into(a, w, n, out)
                }
                .map_err(|e| e.to_string())
            },
            |out| layout.score(black_box(a), black_box(&w), out),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_payload_zero_and_padding() {
        let t = Tile {
            rows: 2,
            cols: 2,
            ld: 3,
            stride: 3,
        };
        let nan = f32::from_bits(0x7fc0_4321);
        let mut out = [77.; 6];
        t.copy(&[nan, -0., 99., 1., 2., 99.], &mut out).unwrap();
        let expected = [nan, 1., 77., -0., 2., 77.];
        check("tile", &out, &expected, f32::to_bits).unwrap();
        for (i, x) in [(0, f32::NAN), (2, 0.), (3, 0.)] {
            let mut changed = out;
            changed[i] = x;
            assert!(check("tile", &changed, &expected, f32::to_bits).is_err());
        }
    }

    #[test]
    fn dot_widens_before_multiplying() {
        assert_eq!(
            arbor_reference::dot(&[f32::MAX; 9], &[2.; 9]).unwrap(),
            18. * f64::from(f32::MAX)
        );
        assert!(arbor_reference::dot(&[1.], &[]).is_err());
    }

    #[test]
    fn nonzero_base_empty_row_and_input_checks() {
        let a = CsrView::new(2, 2, &[14, 14, 15], &[1], &[2_f32]).unwrap();
        for padded in [false, true] {
            let layout = Scores { outputs: 2, padded };
            let stride = layout.stride().unwrap();
            let mut out = vec![77.; 2 * stride];
            let weights = if padded {
                [1., 3., 2., 4.]
            } else {
                [1., 2., 3., 4.]
            };
            let mut bad = weights;
            bad[0] = f64::NAN;
            assert!(layout.score(a, &bad, &mut out).is_err());
            assert!(out.iter().all(|&x| x == 77.));
            layout.score(a, &weights, &mut out).unwrap();
            assert_eq!(&out[..2], &[0., 0.]);
            assert_eq!(&out[stride..stride + 2], &[6., 8.]);
            assert!(
                out.chunks_exact(stride)
                    .all(|r| r[2..].iter().all(|&x| x == 77.))
            );
            assert!(layout.score(a, &[f64::MAX; 4], &mut out).is_err());
        }
    }
}
