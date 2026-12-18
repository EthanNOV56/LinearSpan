//! Regime 4 proxies for the full symmetric, ordinary-scale grid only.
//! Original benchmark code under the workspace license. No downstream code.
//! AMD 0.2.2 uses its default dense multiplier (10, threshold 500 for n=2500).
//! The only production symbolic routine below is an untimed cross-check.

use linearspan::CscView;

type Matrix<'a> = CscView<'a, f64>;

fn order(a: Matrix<'_>) -> Result<(Vec<usize>, Vec<usize>, amd::Info), String> {
    if a.nrows() != a.ncols() {
        return Err("grid AMD requires a square matrix".into());
    }
    amd::order(
        a.nrows(),
        a.col_ptr(),
        a.row_idx(),
        &amd::Control::default(),
    )
    .map_err(|e| format!("grid AMD: {e:?}"))
}

// Symbolic LDL by row reach. Full symmetric storage lets us read the
// permuted upper triangle directly. Each earlier neighbor's path through
// the partial elimination tree contributes once per row up to its first
// marked ancestor. O(nnz(A) + nnz(L)) work, O(n) additional space.
fn strict_count(a: Matrix<'_>, perm: &[usize], inv: &[usize]) -> Result<usize, String> {
    let n = a.ncols();
    let mut parent = vec![n; n];
    let mut seen = vec![n; n];
    let mut count = 0usize;
    for (k, &j) in perm.iter().enumerate() {
        for &i in &a.row_idx()[a.col_ptr()[j]..a.col_ptr()[j + 1]] {
            let mut v = inv[i];
            while v < k && seen[v] != k {
                seen[v] = k;
                count = count.checked_add(1).ok_or("grid fill overflow")?;
                if parent[v] == n {
                    parent[v] = k;
                    break;
                }
                v = parent[v];
            }
        }
    }
    Ok(count)
}

pub(crate) fn amd_with_fill(a: Matrix<'_>) -> Result<(Vec<usize>, Vec<usize>, usize), String> {
    let (p, ip, _) = order(a)?;
    let strict = strict_count(a, &p, &ip)?;
    Ok((p, ip, strict))
}

// Outside timing, verify both implementations for the actual supplied
// permutation and natural order, irrespective of AMD tie breaking.
pub(crate) fn check_fill(
    a: Matrix<'_>,
    p: &[usize],
    ip: &[usize],
    strict: usize,
) -> Result<usize, String> {
    let n = a.ncols();
    if a.nrows() != n
        || p.len() != n
        || ip.len() != n
        || p.iter().enumerate().any(|(k, &j)| ip.get(j) != Some(&k))
    {
        return Err("invalid grid permutation or inverse".into());
    }
    let verify = |perm: &[usize], inv: &[usize]| {
        let actual = strict_count(a, perm, inv)?;
        let other = linearspan::strict_lnz_for_order(n, a.col_ptr(), a.row_idx(), perm)
            .map_err(|e| e.to_string())?;
        if actual != other {
            return Err(format!("grid symbolic disagreement {actual} vs {other}"));
        }
        Ok(actual)
    };
    if verify(p, ip)? != strict {
        return Err("incorrect grid strict fill".into());
    }
    let natural: Vec<_> = (0..n).collect();
    verify(&natural, &natural)
}

// Gather by column after symmetry validation, so A^T x = A x.
fn apply(a: Matrix<'_>, x: &[f64], y: &mut [f64]) {
    for (out, w) in y.iter_mut().zip(a.col_ptr().windows(2)) {
        let range = w[0]..w[1];
        *out = a.values()[range.clone()]
            .iter()
            .zip(&a.row_idx()[range])
            .map(|(&v, &i)| v * x[i])
            .sum();
    }
}

fn squared(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

#[derive(Debug)]
pub(crate) struct Pcg {
    inv: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl Pcg {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            inv: vec![0.; n],
            r: vec![0.; n],
            p: vec![0.; n],
            ap: vec![0.; n],
        }
    }

    // CscView already guarantees finite entries and canonical indices.
    // Rebuild Jacobi and check both triangles on each timed call.
    pub(crate) fn solve(
        &mut self,
        a: Matrix<'_>,
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iter: usize,
    ) -> Result<usize, String> {
        let n = b.len();
        if n != a.nrows()
            || n != a.ncols()
            || n != x.len()
            || n != self.inv.len()
            || !tol.is_finite()
            || tol <= 0.
            || !b.iter().chain(x.iter()).all(|v| v.is_finite())
        {
            return Err("invalid grid PCG input".into());
        }
        for (j, w) in a.col_ptr().windows(2).enumerate() {
            let mut d = 0.;
            for k in w[0]..w[1] {
                let i = a.row_idx()[k];
                let v = a.values()[k];
                if i == j {
                    d = v;
                } else if a.get_or_zero(j, i) != v {
                    return Err("asymmetric grid PCG input".into());
                }
            }
            if d <= 0. || !d.recip().is_finite() {
                return Err("invalid grid Jacobi diagonal".into());
            }
            self.inv[j] = d.recip();
        }
        let norm = squared(b).sqrt();
        if norm == 0. && b.iter().all(|&v| v == 0.) {
            x.fill(0.);
            return Ok(0);
        }
        let limit = norm * tol;
        if !limit.is_normal() {
            return Err("unsupported grid residual scale".into());
        }
        let Self { inv, r, p, ap } = self;
        let mut rho = 0.;
        let mut recursive = 0.;
        for step in 0..=max_iter {
            if step == 0 || recursive <= limit {
                apply(a, x, r);
                for (ri, &bi) in r.iter_mut().zip(b) {
                    *ri = bi - *ri;
                }
                if squared(r).sqrt() <= limit {
                    return Ok(step);
                }
                // Restart from the true residual on a false convergence.
                rho = 0.;
            }
            if step == max_iter {
                break;
            }
            // Reuse Ap for z before the next matrix product.
            let mut next = 0.;
            for ((z, &ri), &di) in ap.iter_mut().zip(r.iter()).zip(inv.iter()) {
                *z = ri * di;
                next += ri * *z;
            }
            if !next.is_finite() || next <= 0. {
                return Err("grid PCG preconditioner breakdown".into());
            }
            if rho == 0. {
                p.copy_from_slice(ap);
            } else {
                let beta = next / rho;
                for (pi, &zi) in p.iter_mut().zip(ap.iter()) {
                    *pi = zi + beta * *pi;
                }
            }
            rho = next;
            apply(a, p, ap);
            let curvature: f64 = p.iter().zip(ap.iter()).map(|(u, v)| u * v).sum();
            let alpha = rho / curvature;
            if !curvature.is_finite() || !alpha.is_finite() || alpha <= 0. {
                return Err("grid PCG curvature breakdown".into());
            }
            let mut rr = 0.;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                rr += r[i] * r[i];
            }
            recursive = rr.sqrt();
            if !recursive.is_finite() {
                return Err("nonfinite grid PCG residual".into());
            }
        }
        Err(format!("grid PCG exceeded {max_iter} iterations"))
    }
}

// Untimed scatter product in original coordinates for both returned solutions.
pub(crate) fn check_residual(a: Matrix<'_>, b: &[f64], x: &[f64], tol: f64) -> Result<f64, String> {
    if a.ncols() != x.len()
        || a.nrows() != b.len()
        || !tol.is_finite()
        || tol <= 0.
        || !x.iter().chain(b).all(|v| v.is_finite())
    {
        return Err("invalid grid residual input".into());
    }
    let mut r = b.to_vec();
    for (&xj, w) in x.iter().zip(a.col_ptr().windows(2)) {
        for k in w[0]..w[1] {
            r[a.row_idx()[k]] -= a.values()[k] * xj;
        }
    }
    let norm = linearspan::l2_norm(b);
    let relative = linearspan::l2_norm(&r) / norm;
    if !norm.is_finite() || !relative.is_finite() || relative > tol {
        return Err(format!(
            "grid relative residual {relative} fails tolerance {tol}"
        ));
    }
    Ok(relative)
}

#[cfg(test)]
mod tests {
    use super::{CscView, Pcg, amd_with_fill, check_fill, check_residual};
    use crate::data::{build_grid_laplacian_2d, gen_col};

    #[test]
    fn grid_pair() {
        let (mat, _) = build_grid_laplacian_2d(50, 0.01).unwrap();
        let a = mat.as_view();
        let n = a.nrows();
        let (p, ip, strict) = amd_with_fill(a).unwrap();
        let natural = check_fill(a, &p, &ip, strict).unwrap();
        let ls = linearspan::amd_order_csc(a).unwrap();
        let ls_strict = ls.estimated_lnz() - n;
        assert_eq!(
            check_fill(a, ls.perm(), ls.inv_perm(), ls_strict).unwrap(),
            natural
        );
        assert!(check_fill(a, &p, &ip, strict + 1).is_err());
        assert!(check_fill(a, &p, &ip[..n - 1], strict).is_err());
        let rhs = gen_col(n, 950);
        let b = rhs.as_slice();
        let mut x = vec![0.; n];
        let mut reference = Pcg::new(n);
        let it = reference.solve(a, b, &mut x, 1e-10, 2000).unwrap();
        let residual = check_residual(a, b, &x, 1e-10).unwrap();
        assert!((1..=2000).contains(&it));
        assert_eq!(reference.solve(a, b, &mut x, 1e-10, 0).unwrap(), 0);
        x.fill(0.);
        let ls_it = linearspan::solve_spd_cg_into(
            a,
            b,
            &mut x,
            1e-10,
            2000,
            &mut linearspan::Workspace::new(),
        )
        .unwrap();
        let ls_residual = check_residual(a, b, &x, 1e-10).unwrap();
        assert!((1..=2000).contains(&ls_it));
        assert!(residual <= 1e-10 && ls_residual <= 1e-10);
    }

    #[test]
    fn reject_invalid_systems() {
        let mut pcg = Pcg::new(2);
        let mut x = [0.; 2];
        let b = [1., -1.];
        for vals in [[1., 0., 1., 1.], [0., 0., 0., 1.], [1., 2., 2., 1.]] {
            let a = CscView::new(2, 2, &[0, 2, 4], &[0, 1, 0, 1], &vals).unwrap();
            assert!(pcg.solve(a, &b, &mut x, 1e-10, 100).is_err());
        }
        let a = CscView::new(2, 2, &[0, 1, 2], &[0, 1], &[1., 1.]).unwrap();
        assert!(pcg.solve(a, &b, &mut x, 1e-10, 0).is_err());
        assert!(pcg.solve(a, &b, &mut x, f64::NAN, 10).is_err());
        assert!(
            pcg.solve(a, &[1., f64::INFINITY], &mut x, 1e-10, 10)
                .is_err()
        );
        assert!(check_residual(a, &b, &x, 1e-10).is_err());
    }
}
