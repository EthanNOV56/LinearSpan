//! Screen the completed factor by two triangular recurrences. Ordinary
//! columns need only an O(n²) streaming pass. A repaired pivot invalidates
//! the trailing Schur updates, so the cold path replays that suffix.

use linearspan_core::{Error, MatMut, MatRef, Result, minor::PivotProbe};

/// Transpose one triangle in eight-column strips, reading a short
/// strided segment and writing a complete contiguous cache line.
/// The transpose of a row-major input uses the opposite triangle.
fn mirror_columns<const LOWER: bool>(a: &mut MatMut<'_, f64>) -> Option<()> {
    const WIDTH: usize = 8;
    let n = a.nrows();
    let full = n / WIDTH * WIDTH;
    for start in (0..full).step_by(WIDTH) {
        let end = start + WIDTH;
        let outside = if LOWER { end..n } else { 0..start };
        for col in outside {
            let values: [f64; WIDTH] = std::array::from_fn(|r| a[(col, start + r)]);
            a.col_slice_mut(start, col, WIDTH)?.copy_from_slice(&values);
        }
        for row in start..end {
            let columns = if LOWER { row + 1..end } else { start..row };
            for col in columns {
                a[(row, col)] = a[(col, row)];
            }
        }
    }
    for row in full..n {
        let columns = if LOWER { row + 1..n } else { 0..row };
        for col in columns {
            a[(row, col)] = a[(col, row)];
        }
    }
    Some(())
}

pub(super) fn mirror_original(a: &mut MatMut<'_, f64>) {
    if a.is_col_major() && mirror_columns::<true>(a).is_some() {
        return;
    }
    if a.is_row_major() && mirror_columns::<false>(&mut a.reborrow_mut().transpose_mut()).is_some()
    {
        return;
    }
    // Square tiles keep the two sides of the transpose in cache. Only
    // values from the lower triangle are ever read.
    let n = a.nrows();
    const TILE: usize = 32;
    for j0 in (0..n).step_by(TILE) {
        for i0 in (j0..n).step_by(TILE) {
            for j in j0..(j0 + TILE).min(n) {
                for i in i0.max(j + 1)..(i0 + TILE).min(n) {
                    a[(j, i)] = a[(i, j)];
                }
            }
        }
    }
}

pub(super) fn save_diagonal(a: MatRef<'_, f64>, diag: &mut [f64]) {
    for (j, x) in diag.iter_mut().enumerate() {
        *x = a[(j, j)];
    }
}

struct Source<'a> {
    original: Option<MatRef<'a, f64>>,
    diagonal: &'a [f64],
}

impl Source<'_> {
    #[inline]
    fn value(&self, a: MatRef<'_, f64>, i: usize, j: usize) -> f64 {
        if i == j {
            self.diagonal[i]
        } else if let Some(original) = self.original {
            original[(i, j)]
        } else {
            a[(j, i)]
        }
    }

    // Rebuild one column after a correction. Use the exact same lower
    // entries that defined the caller's problem even in the in-place case.
    #[cold]
    fn replay(&self, a: &mut MatMut<'_, f64>, j: usize) -> Result<()> {
        let pivot = a[(j, j)];
        for i in (j + 1)..a.nrows() {
            let mut x = self.value(a.as_ref(), i, j);
            for k in 0..j {
                x = (-a[(i, k)]).mul_add(a[(j, k)], x);
            }
            let value = x / pivot;
            if !value.is_finite() || (x != 0.0 && value == 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!("Cholesky replay lost range at ({i}, {j})"),
                });
            }
            a[(i, j)] = value;
        }
        Ok(())
    }
}

fn propagate(
    a: MatRef<'_, f64>,
    j: usize,
    signed: &mut [f64],
    absolute: &mut [f64],
    (s, g): (f64, f64),
) {
    let start = j + 1;
    if let Some((data, ld)) = a.try_strided_col_major() {
        let col = &data[j * ld + start..j * ld + a.nrows()];
        if g == 0.0 {
            for (y, &v) in signed[start..].iter_mut().zip(col) {
                *y += s * v;
            }
        } else {
            for ((y, b), &v) in signed[start..]
                .iter_mut()
                .zip(&mut absolute[start..])
                .zip(col)
            {
                *y += s * v;
                *b += g * v.abs();
            }
        }
    } else {
        for i in start..a.nrows() {
            let v = a[(i, j)];
            signed[i] += s * v;
            absolute[i] += g * v.abs();
        }
    }
}

pub(super) fn check(
    a: MatMut<'_, f64>,
    original: Option<MatRef<'_, f64>>,
    diagonal: &[f64],
    sums: &mut [f64],
    result: Result<()>,
) -> Result<()> {
    let n = a.nrows();
    if n <= super::tile::STACK_LIMIT && result.is_ok() && bounded(n, |i| (diagonal[i], a[(i, i)])) {
        return Ok(());
    }
    probe(a, original, diagonal, sums, result)
}

pub(super) fn probe(
    mut a: MatMut<'_, f64>,
    original: Option<MatRef<'_, f64>>,
    diagonal: &[f64],
    sums: &mut [f64],
    result: Result<()>,
) -> Result<()> {
    let n = a.nrows();
    let failure = match result {
        Ok(()) => None,
        Err(Error::NotPositiveDefinite {
            pivot_index,
            pivot_value,
        }) => Some((pivot_index, pivot_value)),
        Err(e) => return Err(e),
    };
    let source = Source { original, diagonal };
    sums.fill(0.0);
    let (signed, absolute) = sums.split_at_mut(n);
    let mut replay = false;
    let mut preceding = 0;
    for j in 0..n {
        let failed = failure.is_some_and(|(i, _)| i == j);
        let p = if replay {
            let mut d = diagonal[j];
            for i in 0..j {
                d = (-a[(j, i)]).mul_add(a[(j, i)], d);
            }
            if d > 0.0 { d.sqrt() } else { 0.0 }
        } else if failed {
            0.0
        } else {
            a[(j, j)]
        };
        preceding = if j > 0 && a[(j, j - 1)] != 0.0 {
            preceding + 1
        } else {
            0
        };
        let mut probe = PivotProbe::from_sums(signed[j], absolute[j], preceding);
        probe.finish(diagonal[j], p);
        if probe.suspect() {
            let get = |i, j| source.value(a.as_ref(), i, j);
            let checked = probe.verify(j, p, get, |i, j| a[(i, j)]);
            let corrected = match checked {
                Err(Error::NotPositiveDefinite { .. }) if failed && !replay => {
                    return Err(Error::NotPositiveDefinite {
                        pivot_index: j,
                        pivot_value: failure.map_or(0., |(_, x)| x),
                    });
                }
                other => other?,
            };
            if let Some(col) = corrected {
                replay = true;
                a[(j, j)] = col.diagonal();
                for i in (j + 1)..n {
                    let edge = col.edge(i, |r, c| source.value(a.as_ref(), r, c))?;
                    a[(i, j)] = edge;
                    if edge != 0.0 {
                        // A subsequent pivot depending on this corrected
                        // column must also be evaluated from the original A.
                        signed[i] = f64::INFINITY;
                    }
                }
                continue;
            }
        }
        if replay {
            a[(j, j)] = p;
            source.replay(&mut a, j)?;
        }
        propagate(a.as_ref(), j, signed, absolute, probe.multipliers());
    }
    Ok(())
}

/// Bound both probe multipliers without running the triangular recurrences.
/// Across at most two panels p² = d - ||r||², where r is the
/// strict lower part of the row. On the scales below, rounding in the
/// nonnegative sums of at most 64 squares, subtractions and square root
/// costs less than 2^-44 d, including subnormal terms. Thus p² >= 7d/8
/// implies sqrt(d)/p < 1.1 and ||r||/p < 0.38.
///
/// For S the sum of earlier squared multipliers, Cauchy-Schwarz bounds
/// the next magnitude by 1.2 + 0.4 sqrt(S) with slack for the rounded probe.
/// Hence S_next <= 1.32 S + 3 and sqrt(S) <= sqrt(10 * (1.32^64 - 1)) < 32768.
/// Neither probe can request a correction.
#[inline]
pub(super) fn bounded(n: usize, mut diagonal: impl FnMut(usize) -> (f64, f64)) -> bool {
    const _: () =
        assert!(super::tile::STACK_LIMIT <= 64 && linearspan_core::minor::PROBE_LIMIT > 32768.);
    (0..n).all(|i| {
        let (d, p) = diagonal(i);
        (crate::pow2_f64(-128)..=crate::pow2_f64(128)).contains(&d) && p * p >= (7. / 8.) * d
    })
}
