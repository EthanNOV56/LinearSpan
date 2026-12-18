//! arbor-proxy v1. Independent safe Rust loops for the public caller contracts.
//! Share only the prevalidated CSR buffers. All dense buffers include complete
//! strides, including the final row/column. No downstream source or timings.

use linearspan::CsrView;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Tile {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) ld: usize,
    pub(crate) stride: usize,
}

impl Tile {
    pub(crate) fn copy<T: From<f32>>(self, src: &[f32], dst: &mut [T]) -> Result<(), String> {
        let Self {
            rows,
            cols,
            ld,
            stride,
        } = self;
        if ld < rows
            || stride < cols
            || ld.checked_mul(cols) != Some(src.len())
            || stride.checked_mul(rows) != Some(dst.len())
        {
            return Err("invalid tile extent".into());
        }
        if cols == 0 || rows == 0 {
            return Ok(());
        }
        // Keep a strip of destination rows hot. Stream through each source
        // column with unit stride, including short final strips.
        for start in (0..rows).step_by(32) {
            let end = (start + 32).min(rows);
            let strip = &mut dst[start * stride..end * stride];
            for (j, col) in src.chunks_exact(ld).enumerate() {
                for (row, &x) in strip.chunks_exact_mut(stride).zip(&col[start..end]) {
                    row[j] = T::from(x);
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err("dot lengths differ".into());
    }
    // A product of two finite f32 values fits exactly in f64. Separate
    // multiply and add can vectorize even without native FMA.
    let (a, x) = a.as_chunks::<8>();
    let (b, y) = b.as_chunks::<8>();
    let mut sums = [0.; 8];
    for (u, v) in a.iter().zip(b) {
        for k in 0..8 {
            sums[k] += f64::from(u[k]) * f64::from(v[k]);
        }
    }
    let sum: f64 = x.iter().zip(y).fold(sums.iter().sum(), |s, (&u, &v)| {
        s + f64::from(u) * f64::from(v)
    });
    if !sum.is_finite() {
        return Err("non-finite widening dot".into());
    }
    Ok(sum)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Scores {
    pub(crate) outputs: usize,
    pub(crate) padded: bool,
}

impl Scores {
    pub(crate) fn stride(self) -> Result<usize, String> {
        self.outputs
            .checked_add(if self.padded { 3 } else { 0 })
            .ok_or_else(|| "score stride overflow".into())
    }

    // Input weights are packed rows or packed columns. Output rows have
    // unit column stride. Validate every weight before writing any score.
    pub(crate) fn score(
        self,
        a: CsrView<'_, f32>,
        weights: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        let n = self.outputs;
        let p = a.ncols();
        let stride = self.stride()?;
        if n == 0
            || p.checked_mul(n) != Some(weights.len())
            || a.nrows().checked_mul(stride) != Some(out.len())
        {
            return Err("invalid score extent".into());
        }
        if weights.iter().any(|x| !x.is_finite()) {
            return Err("non-finite weight".into());
        }
        let base = a.indptr()[0];
        for (bounds, row) in a.indptr().windows(2).zip(out.chunks_exact_mut(stride)) {
            let range = bounds[0] - base..bounds[1] - base;
            let cols = &a.indices()[range.clone()];
            let vals = &a.values()[range];
            let scores = &mut row[..n];
            if self.padded {
                for (j, slot) in scores.iter_mut().enumerate() {
                    let w = &weights[j * p..(j + 1) * p];
                    *slot = cols
                        .iter()
                        .zip(vals)
                        .fold(0., |s, (&k, &x)| f64::from(x).mul_add(w[k as usize], s));
                }
            } else {
                scores.fill(0.);
                for (&k, &x) in cols.iter().zip(vals) {
                    let start = k as usize * n;
                    for (slot, &w) in scores.iter_mut().zip(&weights[start..start + n]) {
                        *slot = f64::from(x).mul_add(w, *slot);
                    }
                }
            }
            if scores.iter().any(|x| !x.is_finite()) {
                return Err("score overflow".into());
            }
        }
        Ok(())
    }
}
