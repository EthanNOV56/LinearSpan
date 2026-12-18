//! Native dynamic matrices. Reinterpret a row-major B as the column-major
//! transpose without moving the data, including for the covariance product.
use std::hint::black_box;

use super::{Job, Op, Session, matrix};
use nalgebra::linalg::{SVD, SymmetricEigen};
use nalgebra::{DMatrix, DMatrixView, DVector, DVectorView, Dyn};

pub(super) fn run(session: &mut Session, job: &Job) -> Result<(), String> {
    let rhs = &job.y[..];
    let (m, n) = (job.m, job.n);
    let (rs, cs) = job.strides;
    let x = DMatrixView::<f64, Dyn, Dyn>::from_slice_with_strides(&job.x, m, n, rs, cs);
    let xt = DMatrixView::<f64, Dyn, Dyn>::from_slice_with_strides(&job.x, n, m, cs, rs);
    let y = DVectorView::from_slice(rhs, rhs.len());
    match job.op {
        Op::Norm => {
            let a = DVectorView::from_slice(&job.x, m);
            session.run(|save| {
                let value = black_box(a).norm();
                black_box(value);
                if let Some(dst) = save {
                    dst.push(value);
                }
                Ok(())
            })
        }
        Op::CholRhs => {
            let f = x
                .into_owned()
                .cholesky()
                .ok_or("nalgebra Cholesky failed")?;
            let rhs = DMatrixView::from_slice(&job.y, n, 5);
            let mut out = DMatrix::zeros(n, 5);
            session.run(|save| {
                out.copy_from(&black_box(rhs));
                black_box(&f).solve_mut(&mut out);
                black_box(&out);
                if let Some(dst) = save {
                    dst.extend_from_slice(out.as_slice());
                }
                Ok(())
            })
        }
        Op::CholInverse => {
            let f = x
                .into_owned()
                .cholesky()
                .ok_or("nalgebra Cholesky failed")?;
            session.run(|save| {
                let mut inv = black_box(&f).inverse();
                // nalgebra solves against an identity matrix. Complete a
                // symmetric triangle explicitly for the requested output.
                for j in 0..n {
                    for i in j + 1..n {
                        inv[(j, i)] = inv[(i, j)];
                    }
                }
                black_box(&inv);
                if let Some(dst) = save {
                    dst.extend_from_slice(inv.as_slice());
                }
                Ok(())
            })
        }
        Op::Dot => {
            let a = DVectorView::from_slice(&job.x, m);
            session.run(|save| {
                let s = black_box(a).dot(&black_box(y));
                black_box(s);
                if let Some(dst) = save {
                    dst.push(s);
                }
                Ok(())
            })
        }
        Op::Gemv => {
            let mut out = DVector::zeros(m);
            let t = DMatrixView::from_slice(&job.x, n, m);
            session.run(|save| {
                out.gemv_tr(1., &black_box(t), &black_box(y), 0.);
                black_box(&out);
                if let Some(dst) = save {
                    dst.extend_from_slice(out.as_slice());
                }
                Ok(())
            })
        }
        Op::Gemm | Op::Gram | Op::Weighted | Op::SyrkDiag => {
            let mut out = DMatrix::zeros(n, n);
            let mut wx = if job.op == Op::Weighted {
                DMatrix::zeros(m, n)
            } else {
                DMatrix::zeros(0, 0)
            };
            let b = if job.op == Op::Gemm {
                DMatrixView::<f64, Dyn, Dyn>::from_slice_with_strides(&job.y, n, n, 1, n)
            } else {
                x
            };
            session.run(|save| {
                let a = black_box(x);
                match job.op {
                    Op::Gemm => out.gemm(1., &a, &black_box(b), 0.),
                    Op::Weighted => {
                        let weights = black_box(y);
                        for (mut dest, src) in wx.column_iter_mut().zip(a.column_iter()) {
                            dest.cmpy(1., &src, &weights, 0.);
                        }
                        out.gemm(1., &black_box(xt), &wx, 0.);
                        for j in 0..n {
                            for i in j + 1..n {
                                out[(j, i)] = out[(i, j)];
                            }
                        }
                    }
                    _ => {
                        let scale = if job.op == Op::SyrkDiag {
                            job.scale()
                        } else {
                            1.
                        };
                        out.gemm(scale, &black_box(xt), &a, 0.);
                        if job.op == Op::SyrkDiag {
                            for (j, &d) in black_box(rhs).iter().enumerate() {
                                out[(j, j)] += d;
                            }
                        }
                    }
                }
                black_box(&out);
                if let Some(dst) = save {
                    dst.extend_from_slice(out.as_slice());
                }
                Ok(())
            })
        }
        _ => {
            // Consuming factorizations need a fresh matrix on each call.
            let a = DMatrixView::from_slice(&job.x, m, n);
            session.run(|save| {
                let owned = black_box(a).into_owned();
                match job.op {
                    Op::Cholesky => {
                        let f = owned.cholesky().ok_or("nalgebra Cholesky failed")?;
                        black_box(&f);
                        if let Some(dst) = save {
                            let l = f.l_dirty();
                            matrix(dst, n, n, |i, j| if i >= j { l[(i, j)] } else { 0. });
                        }
                    }
                    Op::Solve => {
                        let sol = owned
                            .lu()
                            .solve(&black_box(y))
                            .ok_or("nalgebra LU solve failed")?;
                        black_box(&sol);
                        if let Some(dst) = save {
                            dst.extend_from_slice(sol.as_slice());
                        }
                    }
                    Op::LeastSquares => {
                        let qr = owned.qr();
                        let mut rhs = black_box(y).into_owned();
                        qr.q_tr_mul(&mut rhs);
                        let sol = qr
                            .r()
                            .solve_upper_triangular(&rhs.rows(0, n))
                            .ok_or("nalgebra least squares failed")?;
                        black_box(&sol);
                        if let Some(dst) = save {
                            dst.extend_from_slice(sol.as_slice());
                        }
                    }
                    Op::SymEig => {
                        let f = SymmetricEigen::try_new(owned, f64::EPSILON, 100_000)
                            .ok_or("nalgebra eigensolver failed")?;
                        black_box(&f);
                        if let Some(dst) = save {
                            dst.extend_from_slice(f.eigenvalues.as_slice());
                            dst.extend_from_slice(f.eigenvectors.as_slice());
                        }
                    }
                    Op::Svd => {
                        let f = SVD::try_new(owned, true, true, 5. * f64::EPSILON, 100_000)
                            .ok_or("nalgebra SVD failed")?;
                        black_box(&f);
                        if let Some(dst) = save {
                            dst.extend_from_slice(f.singular_values.as_slice());
                            dst.extend_from_slice(f.u.as_ref().ok_or("missing U")?.as_slice());
                            let vt = f.v_t.as_ref().ok_or("missing V transpose")?;
                            matrix(dst, n, m.min(n), |i, j| vt[(j, i)]);
                        }
                    }
                    _ => return Err("invalid nalgebra solver".into()),
                }
                Ok(())
            })
        }
    }
}
