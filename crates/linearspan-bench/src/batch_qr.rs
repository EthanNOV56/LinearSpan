//! End-to-end small regressions with shared row-major inputs and retained
//! coefficients. All storage, including faer's QR scratch, is warmed once.

use std::hint::black_box;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::qr::no_pivoting::{factor, solve};
use linearspan::{ColMut, ColRef, MatRef, SmallQr, Workspace};

use crate::{bench::Table, data::Rng, timing::pair};

pub(crate) struct FaerQr {
    qr: faer::Mat<f64>,
    coeff: faer::Mat<f64>,
    rhs: faer::Mat<f64>,
    mem: MemBuffer,
}

impl FaerQr {
    pub(crate) fn new(m: usize, p: usize) -> Self {
        let bs = factor::recommended_block_size::<f64>(m, p);
        let req_fac =
            factor::qr_in_place_scratch::<f64>(m, p, bs, faer::Par::Seq, faer::Spec::default());
        let req_sol = solve::solve_lstsq_in_place_scratch::<f64>(m, p, bs, 1, faer::Par::Seq);
        Self {
            qr: faer::Mat::zeros(m, p),
            coeff: faer::Mat::zeros(bs, p),
            rhs: faer::Mat::zeros(m, 1),
            mem: MemBuffer::new(req_fac.or(req_sol)),
        }
    }

    pub(crate) fn solve(&mut self, x: faer::MatRef<'_, f64>, y: faer::MatRef<'_, f64>) {
        self.qr.copy_from(x);
        self.rhs.copy_from(y);
        factor::qr_in_place(
            self.qr.as_mut(),
            self.coeff.as_mut(),
            faer::Par::Seq,
            MemStack::new(&mut self.mem),
            faer::Spec::default(),
        );
        let r = self.qr.as_ref().subrows(0, self.qr.ncols());
        solve::solve_lstsq_in_place(
            self.qr.as_ref(),
            self.coeff.as_ref(),
            r,
            self.rhs.as_mut(),
            faer::Par::Seq,
            MemStack::new(&mut self.mem),
        );
    }

    pub(crate) fn rhs(&self) -> &faer::Mat<f64> {
        &self.rhs
    }
}

const M: usize = 20;
const P: usize = 5;
const COUNT: usize = 10_000;

struct Regression {
    x: [f64; M * P],
    y: [f64; M],
}

impl Regression {
    fn new(rng: &mut Rng) -> Self {
        let mut x = std::array::from_fn(|_| rng.next_sym());
        // The first P rows are strictly diagonally dominant, so all
        // problems are full rank. The independent RHS still has noise.
        for j in 0..P {
            x[j * P + j] += 6.0;
        }
        Self {
            x,
            y: std::array::from_fn(|_| rng.next_sym()),
        }
    }

    fn linearspan(&self, beta: &mut [f64; P], ws: &mut Workspace) -> linearspan::Result<()> {
        SmallQr::solve_ls_into(
            MatRef::from_row_major_slice(&self.x, M, P)?,
            ColRef::from_slice(&self.y),
            1e-12,
            ColMut::from_slice_mut(beta),
            ws,
        )
    }

    fn faer(&self, beta: &mut [f64; P], work: &mut FaerQr) {
        work.solve(
            faer::MatRef::from_row_major_slice(&self.x, M, P),
            faer::MatRef::from_column_major_slice(&self.y, M, 1),
        );
        for (j, b) in beta.iter_mut().enumerate() {
            *b = work.rhs()[(j, 0)];
        }
    }

    // Compute the gradient directly in observation order. Neither implementation's
    // Householder transformations or auxiliary products enter this check.
    fn check(&self, beta: &[f64; P]) -> Result<(), String> {
        let mut grad = [0.; P];
        let mut norm_sq = 0.;
        for (row, y) in self.x.as_chunks::<P>().0.iter().zip(self.y) {
            let r = row.iter().zip(beta).fold(-y, |s, (&x, &b)| x.mul_add(b, s));
            for (g, &x) in grad.iter_mut().zip(row) {
                *g = x.mul_add(r, *g);
                norm_sq += x * x;
            }
        }
        let norm = |v: &[f64]| v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let denom = norm_sq.sqrt() * norm(&self.y) + norm_sq * norm(beta);
        let error = norm(&grad) / denom;
        if !error.is_finite() || error > 1e-12 {
            return Err(format!("scaled normal equation residual {error:e}"));
        }
        Ok(())
    }
}

pub(crate) fn run(table: Table) -> Result<(), String> {
    let mut rng = Rng::new(154);
    let panel: Vec<_> = (0..COUNT).map(|_| Regression::new(&mut rng)).collect();
    let mut ls = vec![[0.; P]; COUNT];
    let mut other = ls.clone();
    let mut ws = Workspace::new();
    let mut work = FaerQr::new(M, P);
    let (mut i, mut j) = (0, 0);
    let (left, right) = pair(
        2,
        10,
        COUNT,
        || {
            black_box(&panel[i])
                .linearspan(&mut ls[i], &mut ws)
                .map_err(|e| e.to_string())?;
            black_box(&ls[i]);
            i = (i + 1) % COUNT;
            Ok(())
        },
        || {
            black_box(&panel[j]).faer(&mut other[j], &mut work);
            black_box(&other[j]);
            j = (j + 1) % COUNT;
            Ok(())
        },
    )?;
    for (k, fit) in panel.iter().enumerate() {
        fit.check(&ls[k])
            .map_err(|e| format!("LinearSpan fit {k}: {e}"))?;
        fit.check(&other[k])
            .map_err(|e| format!("faer fit {k}: {e}"))?;
        for (actual, reference) in ls[k].iter().zip(other[k]) {
            if (actual - reference).abs() > 1e-12 * (1. + reference.abs()) {
                return Err(format!("coefficient mismatch in fit {k}"));
            }
        }
    }
    table.row(
        "SmallQr 10000 distinct 20x5 row-major (reuse)",
        left,
        right,
        None,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationarity_rejects_wrong_coefficients_and_nan() {
        let mut rng = Rng::new(154);
        let mut work = FaerQr::new(M, P);
        let mut ws = Workspace::new();
        let mut beta = [0.; P];
        for _ in 0..9 {
            let fit = Regression::new(&mut rng);
            fit.faer(&mut beta, &mut work);
            fit.check(&beta).unwrap();
            fit.linearspan(&mut beta, &mut ws).unwrap();
            fit.check(&beta).unwrap();
            beta[P - 1] += 1e-7;
            assert!(fit.check(&beta).is_err());
            beta[0] = f64::NAN;
            assert!(fit.check(&beta).is_err());
        }
    }
}
