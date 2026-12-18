use std::hint::black_box;

use linearspan::{
    Cholesky, ColPivQr, ColRef, Lu, Mat, MatRef, Par, SymEig, ThinSvd, Workspace, blas,
};

use super::{Job, Op, Session, error, matrix};

pub(super) fn run(session: &mut Session, job: &Job) -> Result<(), String> {
    let (m, n) = (job.m, job.n);
    let par = if job.threads == 1 {
        Par::Seq
    } else {
        Par::Threads(job.threads)
    };
    let x = if job.row_major() {
        MatRef::from_row_major_slice(&job.x, m, n)
    } else {
        MatRef::from_col_major_slice(&job.x, m, n)
    }
    .map_err(error)?;
    let y = &job.y;
    match job.op {
        Op::Dot => session.run(|save| {
            let s = blas::dot(black_box(&job.x), black_box(y)).map_err(error)?;
            black_box(s);
            if let Some(dst) = save {
                dst.push(s);
            }
            Ok(())
        }),
        Op::Gemv => {
            let mut out = vec![0.; m];
            session.run(|save| {
                blas::gemv_into(0., &mut out, 1., black_box(x), black_box(y)).map_err(error)?;
                black_box(&out);
                if let Some(dst) = save {
                    dst.extend_from_slice(&out);
                }
                Ok(())
            })
        }
        Op::Gemm | Op::Gram | Op::Weighted | Op::Risk => {
            let mut ws = Workspace::new();
            let mut out = if job.row_major() {
                Mat::zeros_row_major(n, n)
            } else {
                Mat::zeros(n, n)
            };
            let b = if job.op == Op::Gemm {
                MatRef::from_col_major_slice(y, n, n).map_err(error)?
            } else {
                x
            };
            session.run(|save| {
                let a = black_box(x);
                match job.op {
                    Op::Gemm => {
                        blas::gemm_into(0., out.as_mut(), 1., a, black_box(b), par, &mut ws)
                    }
                    Op::Gram => blas::gram_xtx_into(out.as_mut(), a, par, &mut ws),
                    Op::Weighted => {
                        blas::gram_xtwx_into(out.as_mut(), a, black_box(y), par, &mut ws)
                    }
                    _ => blas::syrk_plus_diag_into(
                        out.as_mut(),
                        black_box(y),
                        job.scale(),
                        a,
                        par,
                        &mut ws,
                    ),
                }
                .map_err(error)?;
                black_box(&out);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| out[(i, j)]);
                }
                Ok(())
            })
        }
        Op::Cholesky => session.run(|save| {
            let f = Cholesky::factor_with_par(black_box(x), par).map_err(error)?;
            black_box(&f);
            if let Some(dst) = save {
                let l = f.lower_factor();
                matrix(dst, n, n, |i, j| if i >= j { l[(i, j)] } else { 0. });
            }
            Ok(())
        }),
        Op::Solve | Op::LeastSquares => session.run(|save| {
            let rhs = ColRef::from_slice(black_box(y));
            let sol = if job.op == Op::Solve {
                Lu::factor_with_par(black_box(x), par).and_then(|f| f.solve(rhs))
            } else {
                ColPivQr::factor_with_par(black_box(x), par).and_then(|f| f.solve_ls(rhs))
            }
            .map_err(error)?;
            black_box(&sol);
            if let Some(dst) = save {
                dst.extend_from_slice(sol.as_slice());
            }
            Ok(())
        }),
        Op::SymEig => session.run(|save| {
            let f = SymEig::factor_with_par(black_box(x), par).map_err(error)?;
            black_box(&f);
            if let Some(dst) = save {
                dst.extend_from_slice(f.eigenvalues());
                let q = f.eigenvectors();
                matrix(dst, n, n, |i, j| q[(i, j)]);
            }
            Ok(())
        }),
        Op::Svd => session.run(|save| {
            let f = ThinSvd::factor_thin_with_par(black_box(x), par).map_err(error)?;
            black_box(&f);
            if let Some(dst) = save {
                dst.extend_from_slice(f.singular_values());
                let (u, v) = (f.u(), f.v());
                matrix(dst, n, n, |i, j| u[(i, j)]);
                matrix(dst, n, n, |i, j| v[(i, j)]);
            }
            Ok(())
        }),
    }
}
