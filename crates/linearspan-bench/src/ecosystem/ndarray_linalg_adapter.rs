//! LAPACK solvers via ndarray-linalg. The separate ndarray adapter uses matrixmultiply.
use std::hint::black_box;

use ndarray::{ArrayView1, ArrayView2, ShapeBuilder};
use ndarray_linalg::{Cholesky, Eigh, JobSvd, LeastSquaresSvd, SVDDC, Solve, UPLO};

use super::{Job, Op, Session, error, matrix};

pub(super) fn run(session: &mut Session, job: &Job) -> Result<(), String> {
    let (m, n) = (job.m, job.n);
    // Borrow the fixture. Each high-level method makes its own LAPACK work copy.
    let a = ArrayView2::from_shape((m, n).f(), &job.x).map_err(error)?;
    let b = ArrayView1::from(&job.y[..]);
    match job.op {
        Op::Cholesky => session.run(|save| {
            let l = black_box(a).cholesky(UPLO::Lower).map_err(error)?;
            black_box(&l);
            if let Some(dst) = save {
                matrix(dst, n, n, |i, j| l[(i, j)]);
            }
            Ok(())
        }),
        Op::Solve => session.run(|save| {
            let x = black_box(a).solve(&black_box(b)).map_err(error)?;
            black_box(&x);
            if let Some(dst) = save {
                dst.extend(x.iter().copied());
            }
            Ok(())
        }),
        Op::LeastSquares => session.run(|save| {
            let fit = black_box(a).least_squares(&black_box(b)).map_err(error)?;
            black_box(&fit);
            if let Some(dst) = save {
                dst.extend(fit.solution.iter().copied());
            }
            Ok(())
        }),
        Op::SymEig => session.run(|save| {
            let (d, q) = black_box(a).eigh(UPLO::Lower).map_err(error)?;
            black_box((&d, &q));
            if let Some(dst) = save {
                dst.extend(d.iter().copied());
                matrix(dst, n, n, |i, j| q[(i, j)]);
            }
            Ok(())
        }),
        Op::Svd => session.run(|save| {
            let (u, d, vt) = black_box(a).svddc(JobSvd::Some).map_err(error)?;
            let (Some(u), Some(vt)) = (u, vt) else {
                return Err("ndarray-linalg omitted thin singular vectors".into());
            };
            black_box((&d, &u, &vt));
            if let Some(dst) = save {
                let k = m.min(n);
                dst.extend(d.iter().copied());
                matrix(dst, m, k, |i, j| u[(i, j)]);
                matrix(dst, n, k, |i, j| vt[(j, i)]);
            }
            Ok(())
        }),
        _ => Err("unsupported ndarray-linalg operation".into()),
    }
}
