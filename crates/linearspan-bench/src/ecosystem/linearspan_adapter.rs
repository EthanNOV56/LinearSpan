use std::hint::black_box;

use linearspan::{
    Cholesky, ColPivQr, ColRef, GenSymEig, Lu, Mat, MatRef, Par, RealSchur, SymEig, ThinSvd,
    Workspace, blas, durbin_toeplitz_into, solve_discrete_sylvester, solve_spd_cg_op_into,
    solve_symmetric_toeplitz_into, spmm_csr_into, spmv_csr_into,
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
    if matches!(job.op, Op::GridCgMatrixFree | Op::SpmvCsr | Op::SpmmCsr) {
        let (csr, _) = crate::data::build_grid_laplacian_2d_csr(m, job.x[0])?;
        let n_grid = csr.nrows();
        return match job.op {
            Op::GridCgMatrixFree => {
                let inv_diag: Vec<f64> =
                    (0..n_grid).map(|i| csr.get_or_zero(i, i).recip()).collect();
                let mut x_buf = vec![0.0_f64; n_grid];
                let mut ws = Workspace::new();
                session.run(|save| {
                    x_buf.fill(0.0);
                    let a = black_box(&csr);
                    let b = black_box(y);
                    let iters = solve_spd_cg_op_into(
                        n_grid,
                        |v, out| spmv_csr_into(a.as_view(), v, out),
                        |r, z| {
                            for ((dst, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter())
                            {
                                *dst = di * ri;
                            }
                            Ok(())
                        },
                        b,
                        &mut x_buf,
                        1e-10,
                        2_000,
                        &mut ws,
                    )
                    .map_err(error)?;
                    black_box((iters, &x_buf));
                    if let Some(dst) = save {
                        dst.extend_from_slice(&x_buf);
                    }
                    Ok(())
                })
            }
            Op::SpmvCsr => {
                let mut out = vec![0.0_f64; n_grid];
                session.run(|save| {
                    spmv_csr_into(black_box(csr.as_view()), black_box(y), &mut out)
                        .map_err(error)?;
                    black_box(&out);
                    if let Some(dst) = save {
                        dst.extend_from_slice(&out);
                    }
                    Ok(())
                })
            }
            Op::SpmmCsr => {
                let mut out = vec![0.0_f64; n_grid * n];
                session.run(|save| {
                    spmm_csr_into(black_box(csr.as_view()), black_box(y), n, &mut out)
                        .map_err(error)?;
                    black_box(&out);
                    if let Some(dst) = save {
                        matrix(dst, n_grid, n, |i, j| out[i * n + j]);
                    }
                    Ok(())
                })
            }
            _ => Err("unexpected sparse op".into()),
        };
    }
    if matches!(job.op, Op::Toeplitz | Op::Durbin) {
        let mut out = vec![0.0_f64; m];
        let mut ws = Workspace::new();
        return session.run(|save| {
            if job.op == Op::Toeplitz {
                solve_symmetric_toeplitz_into(black_box(values), black_box(y), &mut out, &mut ws)
                    .map_err(error)?;
            } else {
                let res = durbin_toeplitz_into(black_box(values), &mut out, None, &mut ws)
                    .map_err(error)?;
                black_box(res);
            }
            black_box(&out);
            if let Some(dst) = save {
                dst.extend_from_slice(&out);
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
        Op::Sylvester => {
            let nn = n * n;
            let b = MatRef::from_col_major_slice(&y[..nn], n, n).map_err(error)?;
            let c = MatRef::from_col_major_slice(&y[nn..], n, n).map_err(error)?;
            session.run(|save| {
                let sol = solve_discrete_sylvester(black_box(x), black_box(b), black_box(c))
                    .map_err(error)?;
                black_box(&sol);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| sol[(i, j)]);
                }
                Ok(())
            })
        }
        Op::GenSymEig => {
            let b = MatRef::from_col_major_slice(y, n, n).map_err(error)?;
            session.run(|save| {
                let f =
                    GenSymEig::factor_with_par(black_box(x), black_box(b), par).map_err(error)?;
                black_box(&f);
                if let Some(dst) = save {
                    dst.extend_from_slice(f.eigenvalues());
                    let v = f.eigenvectors();
                    matrix(dst, n, n, |i, j| v[(i, j)]);
                }
                Ok(())
            })
        }
        Op::RealSchur => session.run(|save| {
            let f = RealSchur::factor(black_box(x)).map_err(error)?;
            black_box(&f);
            if let Some(dst) = save {
                let (t, z) = (f.t(), f.z());
                matrix(dst, n, n, |i, j| t[(i, j)]);
                matrix(dst, n, n, |i, j| z[(i, j)]);
            }
            Ok(())
        }),
        Op::NearestPsd => session.run(|save| {
            let p = SymEig::nearest_psd(black_box(x), 0.0).map_err(error)?;
            black_box(&p);
            if let Some(dst) = save {
                matrix(dst, n, n, |i, j| p[(i, j)]);
            }
            Ok(())
        }),
        Op::SqrtPsd => session.run(|save| {
            let s = SymEig::factor_with_par(black_box(x), par)
                .and_then(|e| e.sqrt_psd())
                .map_err(error)?;
            black_box(&s);
            if let Some(dst) = save {
                matrix(dst, n, n, |i, j| s[(i, j)]);
            }
            Ok(())
        }),
        Op::GridDirect
        | Op::GridCg
        | Op::GridCgMatrixFree
        | Op::SpmvCsr
        | Op::SpmmCsr
        | Op::Toeplitz
        | Op::Durbin => Err("unexpected specialist op dispatch".into()),
    }
}
