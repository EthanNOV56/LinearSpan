//! Native ndarray and matrixmultiply, with no external BLAS bindings.
use std::hint::black_box;

use ndarray::linalg::{general_mat_mul, general_mat_vec_mul};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ShapeBuilder};

use super::{Job, Op, Session, error, matrix};

pub(super) fn run(session: &mut Session, job: &Job) -> Result<(), String> {
    let (m, n) = (job.m, job.n);
    let shape = (m, n).strides(job.strides);
    let a = ArrayView2::from_shape(shape, &job.x).map_err(error)?;
    let y = ArrayView1::from(&job.y[..]);
    match job.op {
        Op::Norm => {
            let x = ArrayView1::from(&job.x[..]);
            session.run(|save| {
                // The two norm fixtures keep every square in the normal range.
                let a = black_box(x);
                let value = a.dot(&a).sqrt();
                black_box(value);
                if let Some(dst) = save {
                    dst.push(value);
                }
                Ok(())
            })
        }
        Op::Dot => {
            let x = ArrayView1::from(&job.x[..]);
            session.run(|save| {
                let s = black_box(x).dot(&black_box(y));
                black_box(s);
                if let Some(dst) = save {
                    dst.push(s);
                }
                Ok(())
            })
        }
        Op::Gemv => {
            let mut out = Array1::zeros(m);
            session.run(|save| {
                general_mat_vec_mul(1., &black_box(a), &black_box(y), 0., &mut out);
                black_box(&out);
                if let Some(dst) = save {
                    dst.extend(out.iter().copied());
                }
                Ok(())
            })
        }
        Op::Gemm | Op::Gram | Op::Weighted | Op::SyrkDiag => {
            let mut out = if job.row_major_output() {
                Array2::zeros((n, n))
            } else {
                Array2::zeros((n, n).f())
            };
            let b = if job.op == Op::Gemm {
                ArrayView2::from_shape((n, n).f(), &job.y).map_err(error)?
            } else {
                a
            };
            let mut wx = if job.op == Op::Weighted {
                Array2::zeros((m, n).f())
            } else {
                Array2::zeros((0, 0))
            };
            session.run(|save| {
                let x = black_box(a);
                match job.op {
                    Op::Gemm => general_mat_mul(1., &x, &black_box(b), 0., &mut out),
                    Op::Weighted => {
                        let weights = black_box(y);
                        for (mut dest, src) in wx.columns_mut().into_iter().zip(x.columns()) {
                            ndarray::Zip::from(&mut dest)
                                .and(src)
                                .and(weights)
                                .for_each(|d, &v, &w| *d = v * w);
                        }
                        general_mat_mul(1., &x.t(), &wx, 0., &mut out);
                    }
                    _ => {
                        let scale = if job.op == Op::SyrkDiag {
                            job.scale()
                        } else {
                            1.
                        };
                        general_mat_mul(scale, &x.t(), &x, 0., &mut out);
                    }
                }
                if job.op == Op::SyrkDiag {
                    out.diag_mut().scaled_add(1., &black_box(y));
                }
                if job.op == Op::Weighted {
                    for j in 0..n {
                        for i in j + 1..n {
                            out[(j, i)] = out[(i, j)];
                        }
                    }
                }
                black_box(&out);
                if let Some(dst) = save {
                    matrix(dst, n, n, |i, j| out[(i, j)]);
                }
                Ok(())
            })
        }
        _ => Err("operation needs a solver backend".into()),
    }
}
