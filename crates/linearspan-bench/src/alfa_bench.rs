//! Sequential alfa.rs caller contracts on synthetic inputs. Local references
//! are versioned proxies. They do not establish downstream speedups.
use crate::{
    alfa_reference as reference,
    bench::{Baseline, Table},
    timing::pair,
};
use linearspan::{Cholesky, Error, MatMut, MatRef, Par, WeightedMgsBasis, Workspace, blas};
use std::hint::black_box;

fn err(e: Error) -> String {
    e.to_string()
}

fn close(label: &str, got: f64, want: f64) -> Result<(), String> {
    if !got.is_finite() || !want.is_finite() || (got - want).abs() > 1e-12 * (1. + want.abs()) {
        return Err(format!("{label}: got {got}, expected {want}"));
    }
    Ok(())
}

// Guard both ends of each packed output, including repeated projections.
fn guarded(buf: &mut [f64]) -> &mut [f64] {
    let end = buf.len() - 1;
    &mut buf[1..end]
}
fn guards(buf: &[f64]) -> Result<(), String> {
    if buf.first() != Some(&77.) || buf.last() != Some(&77.) {
        return Err("overwritten guard".into());
    }
    Ok(())
}

pub(crate) fn run(table: Table) -> Result<(), String> {
    table.header("Regime 6: alfa.rs Newton and Gram updates (sequential, reuse)");
    for (n, inner) in [(32, 128), (128, 8)] {
        newton(table, n, inner)?;
    }
    gram(table)?;
    panels(table)
}

struct Portfolio {
    covariance: Vec<f64>,
    x: Vec<f64>,
    budget: Vec<f64>,
}

impl Portfolio {
    fn new(n: usize) -> Self {
        let x = (0..n)
            .map(|i| (0.8 + (i % 7) as f64 / 16.) / (n as f64).sqrt())
            .collect();
        // The exponential correlation kernel is SPD.
        let covariance = (0..n * n)
            .map(|k| 0.42_f64.powi((k / n).abs_diff(k % n) as i32))
            .collect();
        Self {
            covariance,
            x,
            budget: vec![1. / n as f64; n],
        }
    }

    // Both sides assemble the negative gradient and Hessian of
    // xᵀΣx / 2 - Σ bᵢ log(xᵢ) inside timing. Solve H dx = -grad.
    fn assemble(&self, h: &mut [f64], rhs: &mut [f64]) {
        h.copy_from_slice(&self.covariance);
        for (i, row) in h.chunks_exact_mut(self.x.len()).enumerate() {
            let b_over_x = self.budget[i] / self.x[i];
            rhs[i] = b_over_x - row.iter().zip(&self.x).map(|(a, x)| a * x).sum::<f64>();
            row[i] += b_over_x / self.x[i];
        }
    }

    fn verify(&self, dx: &[f64]) -> Result<(), String> {
        // Stationarity of the quadratic approximation, independently
        // evaluated via the columns of Σ at the proposed next point.
        let n = self.x.len();
        for i in 0..n {
            let lhs = (0..n)
                .rev()
                .map(|j| self.covariance[j * n + i] * (self.x[j] + dx[j]))
                .sum();
            close(
                "Newton residual",
                lhs,
                self.budget[i] * (self.x[i] - dx[i]) / self.x[i].powi(2),
            )?;
        }
        Ok(())
    }
}

fn solve(h: &mut [f64], rhs: &[f64], dx: &mut [f64], ws: &mut Workspace) -> linearspan::Result<()> {
    let n = rhs.len();
    let mut h = MatMut::from_row_major_slice_mut(h, n, n)?;
    Cholesky::factor_in_place(h.reborrow_mut(), Par::Seq, ws)?;
    Cholesky::solve_with_factor_into(h.as_ref(), rhs.into(), dx.into())
}

fn newton(table: Table, n: usize, inner: usize) -> Result<(), String> {
    let label = format!("Alfa risk Newton {n} reuse");
    let p = Portfolio::new(n);
    let mut ws = Workspace::new();
    let mut h = vec![0.; n * n];
    let mut rhs = vec![0.; n];
    let mut dx = vec![77.; n + 2];
    p.assemble(&mut h, &mut rhs);
    h[n * n - 1] = -1.;
    if !matches!(
        solve(&mut h.clone(), &rhs, guarded(&mut dx), &mut ws),
        Err(Error::NotPositiveDefinite { .. })
    ) || reference::solve(&mut h, &rhs, guarded(&mut dx)).is_ok()
    {
        return Err("expected indefinite Newton system rejection".into());
    }
    let (mut hr, mut br, mut dr) = (h.clone(), rhs.clone(), dx.clone());
    let (left, right) = pair(
        2,
        9,
        inner,
        || {
            black_box(&p).assemble(&mut h, &mut rhs);
            solve(&mut h, &rhs, guarded(&mut dx), &mut ws).map_err(err)?;
            black_box(&dx);
            Ok(())
        },
        || {
            black_box(&p).assemble(&mut hr, &mut br);
            reference::solve(&mut hr, &br, guarded(&mut dr))?;
            black_box(&dr);
            Ok(())
        },
    )?;
    for d in [&mut dx, &mut dr] {
        guards(d)?;
        p.verify(guarded(d))?;
    }
    table.comparison(&label, left, right, None, Baseline::Alfa);
    Ok(())
}

fn gram(table: Table) -> Result<(), String> {
    const N: usize = 32;
    const ROWS: usize = 63;
    let label = "Alfa strategy Gram += XtX 63x32 reuse";
    // Integer multiples of 2^-10 give exact partial sums in every order.
    let x: Vec<_> = (0..N * ROWS)
        .map(|k| ((k * 137 + 11) % 251) as f64 / 1024. - 0.125)
        .collect();
    let mut seed = vec![0.125; N * N];
    for i in 0..N {
        seed[i * N + i] = 1.;
    }
    let mut a = vec![77.; N * N + 2];
    let mut b = a.clone();
    let mut ws = Workspace::new();
    let (left, right) = pair(
        2,
        9,
        32,
        || {
            let g = guarded(&mut a);
            g.copy_from_slice(black_box(&seed));
            let view = MatRef::from_row_major_slice(black_box(&x), ROWS, N).map_err(err)?;
            blas::syrk_into(
                1.,
                MatMut::from_row_major_slice_mut(g, N, N).map_err(err)?,
                1.,
                view.transpose(),
                Par::Seq,
                &mut ws,
            )
            .map_err(err)?;
            black_box(&a);
            Ok(())
        },
        || {
            let g = guarded(&mut b);
            g.copy_from_slice(black_box(&seed));
            reference::update(black_box(&x), N, g)?;
            black_box(&b);
            Ok(())
        },
    )?;
    guards(&a)?;
    guards(&b)?;
    for i in 0..N {
        for j in 0..N {
            let expected = seed[i * N + j]
                + (0..ROWS)
                    .rev()
                    .map(|k| x[k * N + i] * x[k * N + j])
                    .sum::<f64>();
            let k = 1 + i * N + j;
            if a[k].to_bits() != expected.to_bits() || b[k].to_bits() != expected.to_bits() {
                return Err(format!("{label} mismatch at ({i},{j})"));
            }
        }
    }
    table.comparison(label, left, right, None, Baseline::Alfa);
    Ok(())
}

const M: usize = 16;
const CALLS: usize = 100_000;
const TOL: f64 = 1e-10;

struct Panel {
    design: Vec<f64>,
    w: [f64; M],
    kept: [usize; 3],
}

impl Panel {
    fn new(deficient: bool) -> Self {
        let mut design = Vec::new();
        for i in 0..M {
            let u = i as f64 / 8. - 1.;
            design.extend([1., u]);
            if deficient {
                design.push(2. * u);
            }
            design.push(((i * 17 + 5) % 23) as f64 / 16. - 0.5);
        }
        Self {
            design,
            w: std::array::from_fn(|i| ((3 * i) % 11) as f64 / 8.),
            kept: [0, 1, if deficient { 3 } else { 2 }],
        }
    }

    fn view(&self) -> Result<MatRef<'_, f64>, String> {
        MatRef::from_row_major_slice(&self.design, M, self.design.len() / M).map_err(err)
    }

    fn build(&self) -> Result<WeightedMgsBasis, String> {
        WeightedMgsBasis::build(self.view()?, Some(&self.w), TOL).map_err(err)
    }
    fn local(&self) -> Result<reference::Basis, String> {
        reference::Basis::build(&self.design, &self.w, TOL)
    }

    fn check(&self, q: &WeightedMgsBasis, r: &reference::Basis) -> Result<(), String> {
        if q.rank() != 3
            || q.kept_columns() != self.kept
            || r.kept != self.kept
            || r.q.len() != 3 * M
        {
            return Err("wrong MGS rank or retained columns".into());
        }
        for basis in [
            q.basis(),
            MatRef::from_col_major_slice(&r.q, M, 3).map_err(err)?,
        ] {
            for j in 0..3 {
                for k in 0..3 {
                    let inner = (0..M)
                        .map(|i| basis[(i, j)] * basis[(i, k)] * self.w[i])
                        .sum();
                    close("weighted orthogonality", inner, f64::from(j == k))?;
                }
            }
            let x = self.view()?;
            for j in 0..x.ncols() {
                let coeff: [f64; 3] = std::array::from_fn(|k| {
                    (0..M).map(|i| basis[(i, k)] * self.w[i] * x[(i, j)]).sum()
                });
                for i in 0..M {
                    close(
                        "MGS design reconstruction",
                        (0..3).map(|k| basis[(i, k)] * coeff[k]).sum(),
                        x[(i, j)],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn residual(&self, q: &WeightedMgsBasis, y: &[f64], out: &[f64]) -> Result<(), String> {
        let basis = q.basis();
        let x = self.view()?;
        let coeff: [f64; 3] =
            std::array::from_fn(|k| (0..M).map(|i| basis[(i, k)] * self.w[i] * y[i]).sum());
        for i in 0..M {
            let fit = (0..3).map(|k| basis[(i, k)] * coeff[k]).sum::<f64>();
            close("MGS reconstruction", out[i] + fit, y[i])?;
        }
        for j in 0..x.ncols() {
            close(
                "weighted residual",
                (0..M).map(|i| x[(i, j)] * self.w[i] * out[i]).sum(),
                0.,
            )?;
        }
        Ok(())
    }
}

fn panels(table: Table) -> Result<(), String> {
    table.header("Regime 6: alfa.rs weighted MGS panels (100000 RHS per sample)");
    // The first coordinate is injective. Precompute outside both timers.
    let rhs: Vec<[f64; M]> = (0..CALLS)
        .map(|k| {
            std::array::from_fn(|i| {
                (((2 * i + 1) * (k + 1) + 71 * i * i) % 100_003) as f64 / 50_000. - 1.
            })
        })
        .collect();
    for deficient in [false, true] {
        let panel = Panel::new(deficient);
        let q = panel.build()?;
        let r = panel.local()?;
        panel.check(&q, &r)?;
        let mut a = [77.; M + 2];
        let mut b = a;
        for y in &rhs {
            q.project_residual_into(y, guarded(&mut a)).map_err(err)?;
            r.project(y, guarded(&mut b))?;
            panel.residual(&q, y, guarded(&mut a))?;
            panel.residual(&q, y, guarded(&mut b))?;
        }
        for reuse in [false, true] {
            let mut i = 0;
            let mut j = 0;
            let (left, right) = pair(
                2,
                9,
                CALLS,
                || {
                    let y = black_box(&rhs[i]);
                    i = (i + 1) % CALLS;
                    let owned;
                    let basis = if reuse {
                        &q
                    } else {
                        owned = black_box(&panel).build()?;
                        &owned
                    };
                    basis
                        .project_residual_into(y, guarded(&mut a))
                        .map_err(err)?;
                    black_box(&a);
                    Ok(())
                },
                || {
                    let y = black_box(&rhs[j]);
                    j = (j + 1) % CALLS;
                    let owned;
                    let basis = if reuse {
                        &r
                    } else {
                        owned = black_box(&panel).local()?;
                        &owned
                    };
                    basis.project(y, guarded(&mut b))?;
                    black_box(&b);
                    Ok(())
                },
            )?;
            for buf in [&mut a, &mut b] {
                guards(buf)?;
                panel.residual(&q, &rhs[CALLS - 1], guarded(buf))?;
            }
            let mode = if reuse { "reuse" } else { "build+project" };
            let label = format!(
                "Alfa MGS 16x{} rank3 {mode} 100000 RHS",
                panel.design.len() / M
            );
            table.comparison(&label, left, right, None, Baseline::Alfa);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direction_sign_and_stationarity() {
        let p = Portfolio::new(32);
        let mut h = [0.; 1024];
        let mut rhs = [0.; 32];
        let mut dx = [0.; 32];
        p.assemble(&mut h, &mut rhs);
        solve(&mut h, &rhs, &mut dx, &mut Workspace::new()).unwrap();
        p.verify(&dx).unwrap();
        assert!(p.verify(&dx.map(|a| -a)).is_err());
        p.assemble(&mut h, &mut rhs);
        reference::solve(&mut h, &rhs, &mut dx).unwrap();
        p.verify(&dx).unwrap();
        p.assemble(&mut h, &mut rhs);
        h[1023] = -1.;
        assert!(reference::solve(&mut h.clone(), &rhs, &mut dx).is_err());
        assert!(matches!(
            solve(&mut h, &rhs, &mut dx, &mut Workspace::new()),
            Err(Error::NotPositiveDefinite { .. })
        ));
    }

    #[test]
    fn rank_and_inactive_row_reconstruction() {
        let p = Panel::new(true);
        let q = p.build().unwrap();
        let r = p.local().unwrap();
        p.check(&q, &r).unwrap();
        let y = std::array::from_fn::<_, M, _>(|i| (i % 3) as f64);
        let mut out = [0.; M];
        q.project_residual_into(&y, &mut out).unwrap();
        p.residual(&q, &y, &out).unwrap();
        // Orthogonality alone would miss corruption of a zero-weight row.
        out[0] += 1.;
        assert!(p.residual(&q, &y, &out).is_err());
    }

    #[test]
    fn near_collinear_cutoff() {
        for (delta, expected) in [(1e-12, 2), (1e-8, 3)] {
            let mut panel = Panel::new(false);
            for (i, row) in panel.design.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                row[2] = row[1] + delta * (i % 2) as f64;
            }
            let q = panel.build().unwrap();
            let r = panel.local().unwrap();
            assert_eq!(q.kept_columns(), &[0, 1, 2][..expected]);
            assert_eq!(r.kept, q.kept_columns());
        }
    }
}
