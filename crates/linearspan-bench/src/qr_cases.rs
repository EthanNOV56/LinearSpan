//! Checked inputs for the owned QR factorization timings.
use crate::data::{ls_to_faer, rel_vec_diff};
use linearspan::{Col, ColPivQr, Mat, Par, UnpivotedQr};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QrCase {
    Adaptive,
    Forced,
    LateDependency,
    Ordered,
}

impl QrCase {
    pub(crate) const ALL: [Self; 4] = [
        Self::Adaptive,
        Self::Forced,
        Self::LateDependency,
        Self::Ordered,
    ];

    pub(crate) fn deficient(self) -> bool {
        matches!(self, Self::Forced | Self::LateDependency)
    }

    /// Call after setting faer's global parallelism, outside both timers.
    pub(crate) fn prepare(
        self,
        base: &Mat<f64>,
        par: Par,
    ) -> Result<(Mat<f64>, faer::Mat<f64>), String> {
        let (m, p) = base.shape();
        if m < p || p < 2 {
            return Err(format!("expected m >= p >= 2, got {m}x{p}"));
        }
        // gen_dense entries lie in [-1,1]. For Ordered, perturb diag(1,4,...)
        // by at most 1/2 in Frobenius norm. Thus kappa <= 9 and a greedy
        // pivoted restart must move column zero out of the first position.
        if self == Self::Ordered
            && (0..p).any(|j| (0..m).any(|i| !(-1.0..=1.0).contains(&base[(i, j)])))
        {
            return Err("ordered QR requires bounded gen_dense input".into());
        }
        let scale = 0.5 / ((m as f64) * (p as f64)).sqrt();
        let a = Mat::from_fn(m, p, |i, j| match self {
            Self::Forced if j == 0 => 0.,
            // A duplicate final column has a normal peak. It defeats the
            // zero-column screen and exposes a dependency after the prefix.
            Self::LateDependency if j == p - 1 => base[(i, 0)],
            Self::Ordered => {
                let d = if i != j {
                    0.
                } else if j == 0 {
                    1.
                } else {
                    4.
                };
                d + scale * base[(i, j)]
            }
            _ => base[(i, j)],
        });
        let f = ls_to_faer(a.as_ref());
        self.validate(&a, &f, par)
            .map_err(|e| format!("QR {self:?} {m}x{p}: {e}"))?;
        Ok((a, f))
    }

    fn validate(self, a: &Mat<f64>, f: &faer::Mat<f64>, par: Par) -> Result<(), String> {
        let (m, p) = a.shape();
        let rank = p - usize::from(self.deficient());
        let qr = ColPivQr::factor_with_par(a.as_ref(), par).map_err(|e| e.to_string())?;
        let identity: Vec<_> = (0..p).collect();
        if qr.rank() != rank || (self == Self::Ordered && qr.pivot_order() != identity) {
            return Err(format!(
                "unexpected rank {} or permutation {:?}",
                qr.rank(),
                qr.pivot_order()
            ));
        }
        let gram = f.transpose() * f;
        if self == Self::Adaptive {
            // Pair LinearSpan's UnpivotedQr directly against faer's unpivoted QR
            // on the unmodified full-rank design. Validate both R factors before timing.
            let uqr = UnpivotedQr::factor_with_par(a.as_ref(), par).map_err(|e| e.to_string())?;
            if uqr.nrows() != m || uqr.ncols() != p {
                return Err("LinearSpan UnpivotedQr shape mismatch".into());
            }
            let uqr_r = ls_to_faer(uqr.r_factor());
            check_factor(&gram, uqr_r.as_ref(), &identity, m, rank)
                .map_err(|e| format!("LinearSpan unpivoted {e}"))?;
            check_factor(&gram, f.qr().thin_R(), &identity, m, rank)
                .map_err(|e| format!("faer original order {e}"))?;
        }
        let r = ls_to_faer(qr.r_factor());
        check_factor(&gram, r.as_ref(), qr.pivot_order(), m, rank)
            .map_err(|e| format!("LinearSpan {e}"))?;
        let (q, r, perm) = if self == Self::Ordered {
            let raw = f.qr();
            (raw.compute_thin_Q(), raw.thin_R().to_owned(), identity)
        } else {
            let raw = f.col_piv_qr();
            (
                raw.compute_thin_Q(),
                raw.thin_R().to_owned(),
                raw.P().arrays().0.to_vec(),
            )
        };
        check_factor(&gram, r.as_ref(), &perm, m, rank).map_err(|e| format!("faer {e}"))?;

        // A consistent RHS exercises every independent column.
        let apply = |x: &[f64]| Col::from_fn(m, |i| (0..p).map(|j| a[(i, j)] * x[j]).sum::<f64>());
        let mut beta: Vec<_> = (0..p).map(|j| if j % 2 == 0 { 1. } else { -1. }).collect();
        if self == Self::LateDependency {
            // Keep a nonzero contribution from the duplicate pair.
            beta[p - 1] = 0.5;
        }
        let y = apply(&beta);
        let ls = qr.solve_ls(y.as_ref()).map_err(|e| e.to_string())?;
        // Solve only the nonsingular leading triangular system. Scatter
        // through the forward permutation, leaving omitted entries zero.
        let mut reference = vec![0.; p];
        for i in (0..rank).rev() {
            let rhs: f64 = (0..m).map(|k| q[(k, i)] * y[k]).sum();
            let tail: f64 = (i + 1..rank).map(|j| r[(i, j)] * reference[perm[j]]).sum();
            reference[perm[i]] = (rhs - tail) / r[(i, i)];
        }
        for (name, x, order) in [
            ("LinearSpan", ls.as_slice(), qr.pivot_order()),
            ("faer", reference.as_slice(), perm.as_slice()),
        ] {
            if x.len() != p {
                return Err(format!("{name} invalid solution length"));
            }
            if rank < p {
                let dropped = order[rank];
                let allowed = dropped == 0 || (self == Self::LateDependency && dropped == p - 1);
                if !allowed || x[dropped] != 0. {
                    return Err(format!(
                        "{name} invalid basic solution, dropped column {dropped}"
                    ));
                }
            }
            let residual = rel_vec_diff(apply(x).as_slice(), y.as_slice());
            if !residual.is_finite() || residual > 1e-12 {
                return Err(format!("{name} relative residual {residual:e}"));
            }
        }
        Ok(())
    }
}

// Validate R independently of column order and reflector sign via
// R^T R = P^T A^T A P. No normal equations are solved.
fn check_factor(
    gram: &faer::Mat<f64>,
    r: faer::MatRef<'_, f64>,
    perm: &[usize],
    m: usize,
    rank: usize,
) -> Result<(), String> {
    let p = gram.ncols();
    let mut sorted = perm.to_vec();
    sorted.sort_unstable();
    if r.shape() != (p, p) || sorted.into_iter().ne(0..p) {
        return Err("invalid R dimensions or permutation".into());
    }
    let max_diag = (0..p).map(|i| r[(i, i)].abs()).fold(0., f64::max);
    let tol = m as f64 * f64::EPSILON * max_diag;
    if (0..p).any(|i| (r[(i, i)].abs() > tol) != (i < rank)) {
        return Err(format!("expected rank {rank} at tolerance {tol:e}"));
    }
    let product = r.transpose() * r;
    let mut err = 0.;
    let mut norm = 0.;
    for j in 0..p {
        for i in 0..p {
            if !r[(i, j)].is_finite() || (i > j && r[(i, j)] != 0.) {
                return Err(format!("invalid upper triangle at ({i},{j})"));
            }
            let value = gram[(perm[i], perm[j])];
            err += (product[(i, j)] - value).powi(2);
            norm += value * value;
        }
    }
    let residual = (err / norm).sqrt();
    if !residual.is_finite() || residual > 1e-12 {
        return Err(format!("relative Gram residual {residual:e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Par, QrCase};
    use crate::data::gen_dense;

    #[test]
    fn full_and_deficient_designs_verify_at_panel_boundaries() {
        for (m, p) in [(24, 6), (65, 65), (150, 97)] {
            let base = gen_dense(m, p, 95);
            for case in QrCase::ALL {
                let (a, _) = case.prepare(&base, Par::Seq).unwrap();
                if case == QrCase::LateDependency {
                    assert!((0..m).all(|i| a[(i, 0)] == a[(i, p - 1)]));
                    assert!((0..p).all(|j| (0..m).any(|i| a[(i, j)] != 0.0)));
                }
            }
        }
    }
}
