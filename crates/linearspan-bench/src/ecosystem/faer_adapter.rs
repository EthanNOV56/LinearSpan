use std::hint::black_box;

use super::{Job, Op, Session, matrix};
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{self, BlockStructure};
use faer::linalg::solvers::{DenseSolveCore, Solve, SolveLstsq};
use faer::{Accum, Mat, MatRef, Par, Side};

pub(super) fn run(session: &mut Session, job: &Job) -> Result<(), String> {
    let rhs = &job.y[..];
    let (m, n) = (job.m, job.n);
    let par = if job.threads == 1 {
        Par::Seq
    } else {
        Par::rayon(job.threads)
    };
    faer::set_global_parallelism(par);
    let a = if job.strides.1 == 1 {
        MatRef::from_row_major_slice_with_stride(&job.x, m, n, job.strides.0)
    } else {
        MatRef::from_column_major_slice(&job.x, m, n)
    };
    let b = MatRef::from_column_major_slice(rhs, rhs.len(), 1);
    match job.op {
        Op::Norm => session.run(|save| {
            let value = black_box(a).norm_l2();
            black_box(value);
            if let Some(dst) = save {
                dst.push(value);
            }
            Ok(())
        }),
        Op::Dot => session.run(|save| {
            let s = black_box(a.col(0)).transpose() * black_box(b.col(0));
            black_box(s);
            if let Some(dst) = save {
                dst.push(s);
            }
            Ok(())
        }),
        Op::Gemv => {
            let mut out = Mat::zeros(m, 1);
            session.run(|save| {
                matmul(
                    out.as_mut(),
                    Accum::Replace,
                    black_box(a),
                    black_box(b),
                    1.,
                    par,
                );
                black_box(&out);
                if let Some(dst) = save {
                    matrix(dst, m, 1, |i, j| out[(i, j)]);
                }
                Ok(())
            })
        }
        Op::Gemm => {
            let right = MatRef::from_column_major_slice(&job.y, n, n);
            let mut out = Mat::zeros(n, n);
            session.run(|save| {
                matmul(
                    out.as_mut(),
                    Accum::Replace,
                    black_box(a),
                    black_box(right),
                    1.,
                    par,
                );
                black_box(&out);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| out[(i, j)]);
                }
                Ok(())
            })
        }
        Op::Gram | Op::Weighted | Op::SyrkDiag => {
            let mut out = vec![0.; n * n];
            let mut wx = if job.op == Op::Weighted {
                Mat::zeros(m, n)
            } else {
                Mat::zeros(0, 0)
            };
            session.run(|save| {
                let x = black_box(a);
                let right = if job.op == Op::Weighted {
                    let w = black_box(rhs);
                    for j in 0..n {
                        for i in 0..m {
                            wx[(i, j)] = w[i] * x[(i, j)];
                        }
                    }
                    wx.as_ref()
                } else {
                    x
                };
                let mut result = if job.row_major_output() {
                    faer::MatMut::from_row_major_slice_mut(&mut out, n, n)
                } else {
                    faer::MatMut::from_column_major_slice_mut(&mut out, n, n)
                };
                let scale = if job.op == Op::SyrkDiag {
                    job.scale()
                } else {
                    1.
                };
                triangular::matmul(
                    result.as_mut(),
                    BlockStructure::TriangularLower,
                    Accum::Replace,
                    x.transpose(),
                    BlockStructure::Rectangular,
                    right,
                    BlockStructure::Rectangular,
                    scale,
                    par,
                );
                for j in 0..n {
                    for i in j + 1..n {
                        result[(j, i)] = result[(i, j)];
                    }
                }
                if job.op == Op::SyrkDiag {
                    for (j, &d) in black_box(rhs).iter().enumerate() {
                        result[(j, j)] += d;
                    }
                }
                black_box(&result);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| result[(i, j)]);
                }
                Ok(())
            })
        }
        Op::CholRhs => {
            let f = a.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
            let rhs = MatRef::from_column_major_slice(&job.y, n, 5);
            let mut out = Mat::zeros(n, 5);
            session.run(|save| {
                out.copy_from(black_box(rhs));
                black_box(&f).solve_in_place(&mut out);
                black_box(&out);
                if let Some(dst) = save {
                    matrix(dst, n, 5, |i, j| out[(i, j)]);
                }
                Ok(())
            })
        }
        Op::CholInverse => {
            let f = a.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
            session.run(|save| {
                let inv = black_box(&f).inverse();
                black_box(&inv);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| inv[(i, j)]);
                }
                Ok(())
            })
        }
        Op::Cholesky => session.run(|save| {
            let f = black_box(a)
                .llt(Side::Lower)
                .map_err(|e| format!("{e:?}"))?;
            black_box(&f);
            if let Some(dst) = save {
                let l = f.L();
                matrix(dst, n, n, |i, j| if i >= j { l[(i, j)] } else { 0. });
            }
            Ok(())
        }),
        Op::Solve | Op::LeastSquares => session.run(|save| {
            let sol = if job.op == Op::Solve {
                black_box(a).partial_piv_lu().solve(black_box(b))
            } else {
                black_box(a).col_piv_qr().solve_lstsq(black_box(b))
            };
            black_box(&sol);
            if let Some(dst) = save {
                matrix(dst, n, 1, |i, j| sol[(i, j)]);
            }
            Ok(())
        }),
        Op::SymEig => session.run(|save| {
            let f = black_box(a)
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("{e:?}"))?;
            black_box(&f);
            if let Some(dst) = save {
                dst.extend((0..m.min(n)).map(|i| f.S().column_vector()[i]));
                let q = f.U();
                matrix(dst, n, n, |i, j| q[(i, j)]);
            }
            Ok(())
        }),
        Op::Svd => session.run(|save| {
            let f = black_box(a).thin_svd().map_err(|e| format!("{e:?}"))?;
            black_box(&f);
            if let Some(dst) = save {
                dst.extend((0..m.min(n)).map(|i| f.S().column_vector()[i]));
                let (u, v) = (f.U(), f.V());
                matrix(dst, m, m.min(n), |i, j| u[(i, j)]);
                matrix(dst, n, m.min(n), |i, j| v[(i, j)]);
            }
            Ok(())
        }),
        Op::Hp | Op::HpReuse | Op::GridDirect | Op::GridCg | Op::Lyapunov => {
            Err("unsupported faer benchmark operation".into())
        }
    }
}
