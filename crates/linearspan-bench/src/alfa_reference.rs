//! alfa-proxy v1. Independent scalar loops derived from the dense and BLAS
//! specifications. No downstream code. These references cover ordinary finite
//! magnitudes in the synthetic panels, with no exponent equilibration.

fn finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

// Row-major, right-looking LLᵀ followed by forward and backward substitution.
// Only the lower triangle is active. All scratch is caller-owned.
pub(crate) fn solve(h: &mut [f64], rhs: &[f64], dx: &mut [f64]) -> Result<(), String> {
    let n = rhs.len();
    if n == 0
        || n.checked_mul(n) != Some(h.len())
        || dx.len() != n
        || !finite(rhs)
        || h.chunks_exact(n)
            .enumerate()
            .any(|(i, row)| !finite(&row[..=i]))
    {
        return Err("invalid Newton system".into());
    }
    for j in 0..n {
        let pivot = &mut h[j * n..];
        if pivot[j] <= 0. || !pivot[j].is_finite() {
            return Err("non-SPD pivot".into());
        }
        pivot[j] = pivot[j].sqrt();
        let root = pivot[j];
        let tail = &mut pivot[n..];
        for row in tail.chunks_exact_mut(n) {
            row[j] /= root;
        }
        // Apply the symmetric rank-one update by streaming contiguous
        // column segments through the upper (unused) part of the pivot row.
        let (top, tail) = pivot.split_at_mut(n);
        for (a, row) in top[j + 1..].iter_mut().zip(tail.chunks_exact(n)) {
            *a = row[j];
        }
        for (k, row) in tail.chunks_exact_mut(n).enumerate() {
            let l = row[j];
            for (v, &u) in row[j + 1..=j + 1 + k].iter_mut().zip(&top[j + 1..]) {
                *v -= l * u;
            }
        }
    }
    for (i, row) in h.chunks_exact(n).enumerate() {
        dx[i] = (rhs[i]
            - row[..i]
                .iter()
                .zip(&dx[..i])
                .map(|(a, b)| a * b)
                .sum::<f64>())
            / row[i];
    }
    for (i, row) in h.chunks_exact(n).enumerate().rev() {
        dx[i] /= row[i];
        let z = dx[i];
        for (v, &l) in dx[..i].iter_mut().zip(row) {
            *v -= z * l;
        }
    }
    if !finite(dx) {
        return Err("nonfinite Newton direction".into());
    }
    Ok(())
}

// G += XᵀX, one symmetric outer product per observation.
pub(crate) fn update(x: &[f64], n: usize, g: &mut [f64]) -> Result<(), String> {
    if n == 0
        || n.checked_mul(n) != Some(g.len())
        || x.is_empty()
        || !x.len().is_multiple_of(n)
        || !finite(x)
        || g.chunks_exact(n)
            .enumerate()
            .any(|(i, row)| !finite(&row[..=i]))
    {
        return Err("invalid Gram input".into());
    }
    for sample in x.chunks_exact(n) {
        for (i, row) in g.chunks_exact_mut(n).enumerate() {
            let a = sample[i];
            for (dst, &b) in row[..=i].iter_mut().zip(sample) {
                *dst += a * b;
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            g[j * n + i] = g[i * n + j];
        }
    }
    Ok(())
}

pub(crate) struct Basis {
    pub(crate) q: Vec<f64>,
    pub(crate) kept: Vec<usize>,
    weights: Vec<f64>,
}

fn dot(w: &[f64], a: &[f64], b: &[f64]) -> f64 {
    w.iter()
        .zip(a)
        .zip(b)
        .map(|((&wi, &ai), &bi)| wi * ai * bi)
        .sum()
}

impl Basis {
    pub(crate) fn build(x: &[f64], w: &[f64], tol: f64) -> Result<Self, String> {
        let m = w.len();
        if m == 0
            || x.is_empty()
            || !x.len().is_multiple_of(m)
            || !finite(x)
            || !finite(w)
            || w.iter().any(|&v| v < 0.)
            || !tol.is_finite()
            || tol < 0.
        {
            return Err("invalid weighted design".into());
        }
        let n = x.len() / m;
        let mut basis = Self {
            q: Vec::with_capacity(x.len()),
            kept: Vec::with_capacity(n),
            weights: w.to_vec(),
        };
        let mut v = vec![0.; m];
        for j in 0..n {
            for (t, row) in v.iter_mut().zip(x.chunks_exact(n)) {
                *t = row[j];
            }
            let original = dot(w, &v, &v).sqrt();
            basis.remove(&mut v)?;
            let residual = dot(w, &v, &v).sqrt();
            if !original.is_finite() || !residual.is_finite() {
                return Err("invalid norm".into());
            }
            if residual > tol * original {
                basis.kept.push(j);
                basis.q.extend(v.iter().map(|x| x / residual));
            }
        }
        Ok(basis)
    }

    fn remove(&self, v: &mut [f64]) -> Result<(), String> {
        for _ in 0..2 {
            for q in self.q.chunks_exact(v.len()) {
                let alpha = dot(&self.weights, q, v);
                if !alpha.is_finite() {
                    return Err("invalid coefficient".into());
                }
                for (t, &qi) in v.iter_mut().zip(q) {
                    *t -= alpha * qi;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn project(&self, y: &[f64], out: &mut [f64]) -> Result<(), String> {
        if y.len() != self.weights.len() || out.len() != y.len() || !finite(y) {
            return Err("invalid projection input".into());
        }
        out.copy_from_slice(y);
        self.remove(out)
    }
}
