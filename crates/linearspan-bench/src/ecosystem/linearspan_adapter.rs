use std::hint::black_box;

use linearspan::{
    Cholesky, ColPivQr, ColRef, Lu, Mat, MatRef, Par, SymEig, ThinSvd, Workspace, blas,
};

use super::{Job, Op, Session, error, matrix};

pub(super) fn run(session: &mut Session, job: &Job) -> Result<(), String> {
    let (m, n) = (job.m, job.n);
    let (values, y) = (&job.x[..], &job.y[..]);
    let par = if job.threads == 1 {
        Par::Seq
    } else {
        Par::Threads(job.threads)
    };
    if matches!(job.op, Op::GridDirect | Op::GridCg) {
        let (grid, _) = crate::data::build_grid_laplacian_2d(m, job.x[0])?;
        return session.run(|save| {
            let a = black_box(&grid);
            let b = black_box(y);
            let sol = if job.op == Op::GridDirect {
                linearspan::SparseCholesky::factor(a).and_then(|f| f.solve(b))
            } else {
                a.solve_spd_cg(b, 1e-10, 2_000)
            }
            .map_err(error)?;
            black_box(&sol);
            if let Some(dst) = save {
                dst.extend_from_slice(&sol);
            }
            Ok(())
        });
    }
    let (rs, cs) = job.strides;
    let x = MatRef::from_strided_slice(values, m, n, rs, cs).map_err(error)?;
    match job.op {
        Op::Norm => session.run(|save| {
            let norm = linearspan::l2_norm(black_box(values));
            black_box(norm);
            if let Some(dst) = save {
                dst.push(norm);
            }
            Ok(())
        }),
        Op::Dot => session.run(|save| {
            let s = blas::dot(black_box(values), black_box(y)).map_err(error)?;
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
        Op::Gemm | Op::Gram | Op::Weighted | Op::SyrkDiag => {
            let mut ws = Workspace::new();
            let mut out = if job.row_major_output() {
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
        Op::CholRhs => {
            let f = Cholesky::factor(x).map_err(error)?;
            let rhs = MatRef::from_col_major_slice(y, n, 5).map_err(error)?;
            let mut out = Mat::zeros(n, 5);
            let mut ws = Workspace::new();
            session.run(|save| {
                black_box(&f)
                    .solve_mat_into(black_box(rhs), out.as_mut(), par, &mut ws)
                    .map_err(error)?;
                black_box(&out);
                if let Some(dst) = save {
                    matrix(dst, n, 5, |i, j| out[(i, j)]);
                }
                Ok(())
            })
        }
        Op::CholInverse => {
            let f = Cholesky::factor(x).map_err(error)?;
            session.run(|save| {
                let inv = black_box(&f).inverse().map_err(error)?;
                black_box(&inv);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| inv[(i, j)]);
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
                matrix(dst, m, m.min(n), |i, j| u[(i, j)]);
                matrix(dst, n, m.min(n), |i, j| v[(i, j)]);
            }
            Ok(())
        }),
        Op::Hp | Op::HpReuse => {
            let bands = [&job.x[..m], &job.x[m..2 * m - 1], &job.x[2 * m..3 * m - 2]];
            let retained = (job.op == Op::HpReuse)
                .then(|| linearspan::BandedCholesky::factor(&bands))
                .transpose()
                .map_err(error)?;
            session.run(|save| {
                let rhs = black_box(y);
                let sol = match &retained {
                    Some(f) => black_box(f).solve(rhs),
                    None => linearspan::BandedCholesky::factor(black_box(&bands))
                        .and_then(|f| f.solve(rhs)),
                }
                .map_err(error)?;
                black_box(&sol);
                if let Some(dst) = save {
                    dst.extend_from_slice(&sol);
                }
                Ok(())
            })
        }
        Op::Lyapunov => {
            let q = MatRef::from_col_major_slice(y, n, n).map_err(error)?;
            session.run(|save| {
                let sol = linearspan::dense::solve_discrete_lyapunov(black_box(x), black_box(q))
                    .map_err(error)?;
                black_box(&sol);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| sol[(i, j)]);
                }
                Ok(())
            })
        }
        Op::GridDirect | Op::GridCg => Err("unexpected grid shape".into()),
    }
}
