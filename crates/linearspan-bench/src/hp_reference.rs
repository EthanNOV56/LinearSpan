//! penta-ldl-proxy-v1 (MIT OR Apache-2.0). Independent regime 4 reference
//! for the StatOxide HP workload in release-readiness.md. No caller code
//! or timings. Assumes ordinary HP scales, without pivot certification
//! or equilibration. Both compact and padded lower bands are accepted.

type Bands<'a> = [&'a [f64]; 3];

fn checked([d, e, f]: Bands<'_>) -> Result<Bands<'_>, String> {
    let n = d.len();
    if n < 3 || (e.len() != n - 1 && e.len() != n) || (f.len() != n - 2 && f.len() != n) {
        return Err("invalid pentadiagonal shape".into());
    }
    let active = [d, &e[..n - 1], &f[..n - 2]];
    if active
        .iter()
        .any(|band| band.iter().any(|v| !v.is_finite()))
    {
        return Err("non-finite pentadiagonal input".into());
    }
    Ok(active)
}

#[derive(Debug)]
pub(crate) struct PentaLdl {
    // Each column stores 1/D[j], L[j+1,j], L[j+2,j] with unit diagonal L.
    cols: Vec<[f64; 3]>,
}

impl PentaLdl {
    pub(crate) fn factor(a: Bands<'_>) -> Result<Self, String> {
        let [d, e, f] = checked(a)?;
        let mut cols = Vec::new();
        cols.try_reserve_exact(d.len())
            .map_err(|err| err.to_string())?;
        // Carry only the Schur complement corrections to the next 2x2.
        let (mut dd, mut de, mut tail) = (0., 0., 0.);
        for (i, &diag) in d.iter().enumerate() {
            let pivot = diag - dd;
            let inv = 1. / pivot;
            if pivot <= 0. || !pivot.is_finite() || !inv.is_finite() {
                return Err(format!("invalid LDL pivot at {i}"));
            }
            let a1 = e.get(i).copied().unwrap_or_default() - de;
            let a2 = f.get(i).copied().unwrap_or_default();
            let l1 = a1 * inv;
            let l2 = a2 * inv;
            if !l1.is_finite()
                || !l2.is_finite()
                || (l1 == 0. && a1 != 0.)
                || (l2 == 0. && a2 != 0.)
            {
                return Err(format!("LDL factor out of range at {i}"));
            }
            cols.push([inv, l1, l2]);
            dd = tail + a1 * l1;
            de = a2 * l1;
            tail = a2 * l2;
        }
        Ok(Self { cols })
    }

    pub(crate) fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, String> {
        let mut out = vec![0.; self.cols.len()];
        self.solve_into(rhs, &mut out)?;
        Ok(out)
    }

    pub(crate) fn solve_into(&self, rhs: &[f64], out: &mut [f64]) -> Result<(), String> {
        if rhs.len() != self.cols.len()
            || out.len() != rhs.len()
            || rhs.iter().any(|v| !v.is_finite())
        {
            return Err("invalid pentadiagonal solve input".into());
        }
        // Accumulate contributions to the next two RHS entries. Fuse D^-1.
        let (mut u, mut v) = (0., 0.);
        for ((&[inv, l1, l2], &b), x) in self.cols.iter().zip(rhs).zip(out.iter_mut()) {
            let y = b - u;
            *x = y * inv;
            (u, v) = (v + l1 * y, l2 * y);
        }
        (u, v) = (0., 0.);
        for (&[_, l1, l2], x) in self.cols.iter().zip(out).rev() {
            *x -= l1 * u + l2 * v;
            if !x.is_finite() {
                return Err("pentadiagonal solution out of range".into());
            }
            (u, v) = (*x, u);
        }
        Ok(())
    }

    pub(crate) fn trace(&self, b: Bands<'_>) -> Result<f64, String> {
        let [d, e, f] = checked(b)?;
        if d.len() != self.cols.len() {
            return Err("pentadiagonal trace shape mismatch".into());
        }
        // S = A^-1. Keep S[i+1:i+3,i+1:i+3] on the stack. Multiplying
        // S L = L^-T D^-1 recovers the three needed entries in column i.
        let (mut s11, mut s12, mut s22) = (0., 0., 0.);
        let (mut sum, mut correction) = (0., 0.);
        for (i, &[inv, l1, l2]) in self.cols.iter().enumerate().rev() {
            let s01 = -(l1 * s11 + l2 * s12);
            let s02 = -(l1 * s12 + l2 * s22);
            let s00 = inv - (l1 * s01 + l2 * s02);
            (s11, s12, s22) = (s00, s01, s11);
            let off = e.get(i).copied().unwrap_or_default() * s01
                + f.get(i).copied().unwrap_or_default() * s02;
            let term = d[i] * s00 + 2. * off - correction;
            let next = sum + term;
            correction = (next - sum) - term;
            sum = next;
        }
        if !sum.is_finite() {
            return Err("pentadiagonal trace out of range".into());
        }
        Ok(sum)
    }
}

/// Untimed relative residual in the original coordinates, shared by both solvers.
pub(crate) fn check_solution(a: Bands<'_>, rhs: &[f64], x: &[f64]) -> Result<f64, String> {
    let [d, e, f] = checked(a)?;
    let n = d.len();
    if rhs.len() != n || x.len() != n {
        return Err("HP residual shape mismatch".into());
    }
    let (mut rr, mut bb) = (0., 0.);
    for i in 0..n {
        let mut r = d[i] * x[i] - rhs[i];
        if i >= 1 {
            r += e[i - 1] * x[i - 1];
        }
        if i >= 2 {
            r += f[i - 2] * x[i - 2];
        }
        if i + 1 < n {
            r += e[i] * x[i + 1];
        }
        if i + 2 < n {
            r += f[i] * x[i + 2];
        }
        rr += r * r;
        bb += rhs[i] * rhs[i];
    }
    let rel = rr.sqrt() / bb.sqrt();
    if !bb.is_finite() || !rel.is_finite() || rel > 1e-11 {
        return Err(format!("invalid HP relative residual {rel:e}"));
    }
    Ok(rel)
}

#[cfg(test)]
mod tests {
    fn require(condition: bool) -> Result<(), String> {
        condition
            .then_some(())
            .ok_or_else(|| "HP reference check failed".into())
    }
    use super::{PentaLdl, check_solution};

    #[test]
    fn small_exact_inverse() -> Result<(), String> {
        // 1185 A^-1 has bands [293,228,227,170], [-72,66,-65], [-104,-45], [35].
        let a: [&[f64]; 3] = [&[5., 6., 7., 8.], &[1., -1., 2.], &[2., 1.]];
        let ldl = PentaLdl::factor(a)?;
        let rhs = [1., 0., 0., 0.];
        let x = ldl.solve(&rhs)?;
        check_solution(a, &rhs, &x)?;
        for (value, expected) in x.iter().zip([293., -72., -104., 35.]) {
            require((value * 1185. - expected).abs() < 1e-11)?;
        }
        let identity = ldl.trace([&[1.; 4], &[0.; 3], &[0.; 2]])?;
        let general = ldl.trace([&[1.; 4], &[2., -1., 3., f64::NAN], &[-1., 2.]])?;
        require((identity * 1185. - 918.).abs() < 1e-11)?;
        require((general * 1185. - 136.).abs() < 1e-11)?;
        Ok(())
    }

    #[test]
    fn invalid_inputs() -> Result<(), String> {
        require(PentaLdl::factor([&[], &[], &[]]).is_err())?;
        require(PentaLdl::factor([&[1.; 3], &[0.; 2], &[]]).is_err())?;
        require(PentaLdl::factor([&[1.; 3], &[0.; 2], &[1.]]).is_err())?;
        let a: [&[f64]; 3] = [&[1.; 3], &[0.; 2], &[0.]];
        let ldl = PentaLdl::factor(a)?;
        require(ldl.trace([a[0], a[1], &[f64::NAN]]).is_err())?;
        require(ldl.solve(&[f64::INFINITY; 3]).is_err())?;
        require(ldl.solve_into(&[1.; 3], &mut [0.; 2]).is_err())?;
        require(check_solution(a, &[1.; 3], &[0.; 3]).is_err())?;
        Ok(())
    }
}
