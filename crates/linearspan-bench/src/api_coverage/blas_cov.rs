//! Oracle and benchmark coverage for all remaining `linearspan-blas` APIs.

use std::hint::black_box;

use faer::Accum;
use faer::linalg::matmul::{self as faer_matmul, triangular as faer_tri};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_unit_lower_triangular_in_place,
    solve_upper_triangular_in_place,
};
use linearspan::blas::blas3::{
    gemm_into_with_frame, gemm_workspace_bytes, syr2k_lower_into, syrk_lower_into,
    syrk_lower_into_with_frame, syrk_lower_workspace_bytes,
};
use linearspan::blas::givens::apply_givens_pair;
use linearspan::{
    LowRankPlusDiag, Mat, MatMut, MatRef, Par, ValidatedMat, ValidatedMatRef, Workspace, blas,
};

use crate::bench::Baseline;
use crate::data::{
    col_to_faer_mat, gen_col, gen_dense, gen_spd, gen_symmetric, ls_to_faer, rel_frob_diff_ls,
    rel_frob_diff_ls_vs_faer, rel_vec_diff,
};
use crate::timing::pair;

use super::{CovRunner, DENSE_TOL, check_sym, check_tol, col_from_faer, rel_scalar};

fn run_blas1_and_tiles(runner: &mut CovRunner) -> Result<(), String> {
    let n = 512;
    let x = gen_col(n, 7101);
    let y = gen_col(n, 7102);
    let w = gen_col(n, 7103);
    let xf32: Vec<f32> = x.as_slice().iter().map(|&v| v as f32).collect();
    let yf32: Vec<f32> = y.as_slice().iter().map(|&v| v as f32).collect();

    let wd =
        blas::weighted_dot(x.as_slice(), y.as_slice(), w.as_slice()).map_err(|e| e.to_string())?;
    let wd_ref: f64 = x
        .as_slice()
        .iter()
        .zip(y.as_slice())
        .zip(w.as_slice())
        .map(|((&a, &b), &c)| a * b * c)
        .sum();
    let df32 = blas::dot_f32(&xf32, &yf32).map_err(|e| e.to_string())?;
    let df32_ref: f64 = xf32
        .iter()
        .zip(yf32.iter())
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let sum_ls = blas::sum(x.as_slice()).map_err(|e| e.to_string())?;
    let sum_ref: f64 = x.as_slice().iter().copied().sum();
    let asum_ls = blas::asum(x.as_slice()).map_err(|e| e.to_string())?;
    let asum_ref: f64 = x.as_slice().iter().copied().map(f64::abs).sum();
    let nrm2_ls = blas::nrm2(x.as_slice()).map_err(|e| e.to_string())?;
    let nrm2_ref = linearspan::l2_norm(x.as_slice());
    let sf32_ls = blas::sum_f32_to_f64(&xf32).map_err(|e| e.to_string())?;
    let sf32_ref: f64 = xf32.iter().map(|&v| f64::from(v)).sum();
    let mut y_axpy_f32 = y.as_slice().to_vec();
    blas::axpy_f32_to_f64(2.25, &xf32, &mut y_axpy_f32).map_err(|e| e.to_string())?;
    let y_axpy_f32_ref: Vec<f64> = xf32
        .iter()
        .zip(y.as_slice())
        .map(|(&a, &b)| 2.25_f64.mul_add(f64::from(a), b))
        .collect();

    let mut y_axpy = y.as_slice().to_vec();
    blas::axpy(2.25, x.as_slice(), &mut y_axpy).map_err(|e| e.to_string())?;
    let y_axpy_ref: Vec<f64> = x
        .as_slice()
        .iter()
        .zip(y.as_slice())
        .map(|(&a, &b)| 2.25 * a + b)
        .collect();

    let mut x_scal = x.as_slice().to_vec();
    blas::scal(-1.5, &mut x_scal);
    let mut dst = vec![0.0; n];
    blas::scale_into(&mut dst, -1.5, x.as_slice()).map_err(|e| e.to_string())?;

    let mut va_ip = x.as_slice().to_vec();
    blas::vec_add_in_place(&mut va_ip, y.as_slice()).map_err(|e| e.to_string())?;
    let mut va_in = vec![0.0; n];
    blas::vec_add_into(&mut va_in, x.as_slice(), y.as_slice()).map_err(|e| e.to_string())?;
    let mut vs_ip = x.as_slice().to_vec();
    blas::vec_sub_in_place(&mut vs_ip, y.as_slice()).map_err(|e| e.to_string())?;
    let mut vs_in = vec![0.0; n];
    blas::vec_sub_into(&mut vs_in, x.as_slice(), y.as_slice()).map_err(|e| e.to_string())?;
    let mut had = vec![0.0; n];
    blas::hadamard_mul_into(&mut had, x.as_slice(), y.as_slice()).map_err(|e| e.to_string())?;
    let amax = blas::argmax_abs(x.as_slice())
        .map_err(|e| e.to_string())?
        .ok_or("argmax_abs returned None")?;
    let amax_ref = x
        .as_slice()
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i)
        .ok_or("empty x")?;
    let mut y_xpby = y.as_slice().to_vec();
    blas::xpby(x.as_slice(), -0.5, &mut y_xpby).map_err(|e| e.to_string())?;
    let xpby_ref: Vec<f64> = x
        .as_slice()
        .iter()
        .zip(y.as_slice())
        .map(|(&a, &b)| a - 0.5 * b)
        .collect();
    let mut widened = vec![0.0_f64; n];
    blas::widen_f32_to_f64(&xf32, &mut widened).map_err(|e| e.to_string())?;
    let wid_ref: Vec<f64> = xf32.iter().map(|&v| f64::from(v)).collect();

    // Runtime FMA/SIMD regions (`with_fma`, `with_simd`), `dot_gradual`, & SIMD multi-lane EFT.
    let xs = x.as_slice();
    let ys = y.as_slice();
    let dg = blas::dot_gradual(xs, ys).map_err(|e| e.to_string())?;
    let dg_ref = blas::dot(xs, ys).map_err(|e| e.to_string())?;
    let dg_under = blas::dot_gradual(&[1e-200], &[1e-200]).map_err(|e| e.to_string())?;
    let fma_dot = blas::with_fma(
        #[inline(always)]
        || {
            xs.iter()
                .zip(ys.iter())
                .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc))
        },
    );
    let simd_dot = blas::with_simd(
        #[inline(always)]
        || {
            xs.iter()
                .zip(ys.iter())
                .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc))
        },
    );
    let fma_dot_ref = xs
        .iter()
        .zip(ys.iter())
        .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc));
    let fma_bits_ok = fma_dot.to_bits() == fma_dot_ref.to_bits()
        && simd_dot.to_bits() == fma_dot_ref.to_bits()
        && dg.to_bits() == dg_ref.to_bits()
        && dg_under == 0.0;

    let mut dd_hi = vec![1e16_f64; n];
    let mut dd_lo = vec![0.0_f64; n];
    let mut dd_hi_ref = dd_hi.clone();
    let mut dd_lo_ref = dd_lo.clone();
    blas::dd_add_lanes_in_place(&mut dd_hi, &mut dd_lo, xs).map_err(|e| e.to_string())?;
    for ((hi, lo), &xi) in dd_hi_ref.iter_mut().zip(dd_lo_ref.iter_mut()).zip(xs) {
        let (s, e) = linearspan::two_sum(*hi, xi);
        (*hi, *lo) = linearspan::two_sum(s, *lo + e);
    }
    let dd_add_ok = dd_hi
        .iter()
        .zip(&dd_hi_ref)
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && dd_lo
            .iter()
            .zip(&dd_lo_ref)
            .all(|(a, b)| a.to_bits() == b.to_bits());

    let mut dds_hi = vec![0.0_f64; n];
    let mut dds_lo = vec![0.0_f64; n];
    let mut ddq_hi = vec![0.0_f64; n];
    let mut ddq_lo = vec![0.0_f64; n];
    let mut dds_hi_ref = dds_hi.clone();
    let mut dds_lo_ref = dds_lo.clone();
    let mut ddq_hi_ref = ddq_hi.clone();
    let mut ddq_lo_ref = ddq_lo.clone();
    blas::dd_add_sq_lanes_in_place(&mut dds_hi, &mut dds_lo, &mut ddq_hi, &mut ddq_lo, xs)
        .map_err(|e| e.to_string())?;
    for ((((hi, lo), qhi), qlo), &xi) in dds_hi_ref
        .iter_mut()
        .zip(dds_lo_ref.iter_mut())
        .zip(ddq_hi_ref.iter_mut())
        .zip(ddq_lo_ref.iter_mut())
        .zip(xs)
    {
        let (s, e) = linearspan::two_sum(*hi, xi);
        (*hi, *lo) = linearspan::two_sum(s, *lo + e);
        let p_hi = xi * xi;
        let p_lo = xi.mul_add(xi, -p_hi);
        let (qs, qe) = linearspan::two_sum(*qhi, p_hi);
        (*qhi, *qlo) = linearspan::two_sum(qs, (qe + p_lo) + *qlo);
    }
    let dd_sq_ok = dds_hi
        .iter()
        .zip(&dds_hi_ref)
        .all(|(a, b)| a.to_bits() == b.to_bits())
        && dds_lo
            .iter()
            .zip(&dds_lo_ref)
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && ddq_hi
            .iter()
            .zip(&ddq_hi_ref)
            .all(|(a, b)| a.to_bits() == b.to_bits())
        && ddq_lo
            .iter()
            .zip(&ddq_lo_ref)
            .all(|(a, b)| a.to_bits() == b.to_bits());

    // Bit-preserving RowMajor <-> STb pack/unpack across B in {4, 8, 16}.
    let stb_nrows = 19_usize;
    let stb_stride = 23_usize;
    let stb_pad = 0xdead_beef_cafe_babe_u64;
    let stb_guard = 0x55aa_55aa_55aa_55aa_u64;
    let mut stb_src = vec![0.0_f64; stb_nrows * stb_stride];
    for (idx, slot) in stb_src.iter_mut().enumerate() {
        *slot = match idx % 11 {
            0 => -0.0,
            1 => f64::from_bits(1),
            2 => f64::from_bits(0x7ff0_0000_0000_0123),
            3 => f64::from_bits(0xfff8_0000_0000_4321),
            _ => (idx as f64) * 0.25 - 17.5,
        };
    }
    let mut tile4 = vec![0.0_f64; stb_nrows * 4];
    let mut tile8 = vec![0.0_f64; stb_nrows * 8];
    let mut tile16 = vec![0.0_f64; stb_nrows * 16];
    let mut stb_dst = vec![f64::from_bits(stb_guard); stb_nrows * stb_stride];
    blas::pack_row_major_to_stb_tile::<4>(
        &stb_src, stb_nrows, stb_stride, 1, 3, stb_pad, &mut tile4,
    )
    .map_err(|e| e.to_string())?;
    blas::unpack_stb_tile_to_row_major::<4>(&tile4, stb_nrows, &mut stb_dst, stb_stride, 1, 3)
        .map_err(|e| e.to_string())?;
    let mut stb_ok = true;
    for r in 0..stb_nrows {
        for c in 0..4 {
            let want = if c < 3 {
                stb_src[r * stb_stride + 1 + c].to_bits()
            } else {
                stb_pad
            };
            stb_ok &= tile4[r * 4 + c].to_bits() == want;
        }
        for c in 0..stb_stride {
            let want = if (1..4).contains(&c) {
                stb_src[r * stb_stride + c].to_bits()
            } else {
                stb_guard
            };
            stb_ok &= stb_dst[r * stb_stride + c].to_bits() == want;
        }
    }
    stb_dst.fill(f64::from_bits(stb_guard));
    blas::pack_row_major_to_stb_tile::<8>(
        &stb_src, stb_nrows, stb_stride, 5, 8, stb_pad, &mut tile8,
    )
    .map_err(|e| e.to_string())?;
    blas::unpack_stb_tile_to_row_major::<8>(&tile8, stb_nrows, &mut stb_dst, stb_stride, 5, 8)
        .map_err(|e| e.to_string())?;
    for r in 0..stb_nrows {
        for c in 0..8 {
            stb_ok &= tile8[r * 8 + c].to_bits() == stb_src[r * stb_stride + 5 + c].to_bits();
            stb_ok &= stb_dst[r * stb_stride + 5 + c].to_bits()
                == stb_src[r * stb_stride + 5 + c].to_bits();
        }
    }
    stb_dst.fill(f64::from_bits(stb_guard));
    blas::pack_row_major_to_stb_tile::<16>(
        &stb_src,
        stb_nrows,
        stb_stride,
        3,
        13,
        stb_pad,
        &mut tile16,
    )
    .map_err(|e| e.to_string())?;
    blas::unpack_stb_tile_to_row_major::<16>(&tile16, stb_nrows, &mut stb_dst, stb_stride, 3, 13)
        .map_err(|e| e.to_string())?;
    for r in 0..stb_nrows {
        for c in 0..16 {
            let want = if c < 13 {
                stb_src[r * stb_stride + 3 + c].to_bits()
            } else {
                stb_pad
            };
            stb_ok &= tile16[r * 16 + c].to_bits() == want;
        }
        for c in 0..13 {
            stb_ok &= stb_dst[r * stb_stride + 3 + c].to_bits()
                == stb_src[r * stb_stride + 3 + c].to_bits();
        }
    }

    // Tile transposes (same logical shape 17x13, changing col-major <-> row-major layout).
    let src_cm = gen_dense(17, 13, 7104);
    let mut dst_rm = Mat::<f64>::zeros_row_major(17, 13);
    blas::transpose_tile_col_to_row(src_cm.as_ref(), dst_rm.as_mut()).map_err(|e| e.to_string())?;
    let mut dst_cm = Mat::<f64>::zeros(17, 13);
    blas::transpose_tile_row_to_col(dst_rm.as_ref(), dst_cm.as_mut()).map_err(|e| e.to_string())?;
    let src_f32_cm = Mat::from_fn(17, 13, |i, j| src_cm[(i, j)] as f32);
    let mut dst_w_rm = Mat::<f64>::zeros_row_major(17, 13);
    blas::transpose_tile_col_to_row_widening(src_f32_cm.as_ref(), dst_w_rm.as_mut())
        .map_err(|e| e.to_string())?;
    let src_f32_rm = Mat::from_fn_row_major(17, 13, |i, j| src_cm[(i, j)] as f32);
    let mut dst_w_cm = Mat::<f64>::zeros(17, 13);
    blas::transpose_tile_row_to_col_widening(src_f32_rm.as_ref(), dst_w_cm.as_mut())
        .map_err(|e| e.to_string())?;
    let expected_w = Mat::from_fn(17, 13, |i, j| f64::from(src_cm[(i, j)] as f32));

    let e_b1 = rel_scalar(wd, wd_ref)
        .max(rel_scalar(df32, df32_ref))
        .max(rel_scalar(sum_ls, sum_ref))
        .max(rel_scalar(asum_ls, asum_ref))
        .max(rel_scalar(nrm2_ls, nrm2_ref))
        .max(rel_scalar(sf32_ls, sf32_ref))
        .max(rel_vec_diff(&y_axpy_f32, &y_axpy_f32_ref))
        .max(rel_vec_diff(&y_axpy, &y_axpy_ref))
        .max(rel_vec_diff(&x_scal, &dst))
        .max(rel_vec_diff(&va_ip, &va_in))
        .max(rel_vec_diff(&vs_ip, &vs_in))
        .max(rel_vec_diff(
            &had,
            &x.as_slice()
                .iter()
                .zip(y.as_slice())
                .map(|(&a, &b)| a * b)
                .collect::<Vec<_>>(),
        ))
        .max(rel_vec_diff(&y_xpby, &xpby_ref))
        .max(rel_vec_diff(&widened, &wid_ref))
        .max(rel_frob_diff_ls(dst_cm.as_ref(), src_cm.as_ref()))
        .max(rel_frob_diff_ls(dst_w_cm.as_ref(), expected_w.as_ref()))
        .max(rel_frob_diff_ls(dst_w_rm.as_ref(), expected_w.as_ref()))
        .max(if fma_bits_ok && dd_add_ok && dd_sq_ok && stb_ok {
            0.0
        } else {
            f64::INFINITY
        });

    check_tol("BLAS-1 & tile transposes", e_b1, DENSE_TOL)?;
    runner.record_oracle(
        "BLAS-1 vector ops & tile transposes",
        format!(
            "max_err={e_b1:.2e}, argmax_ok={}, fma_dd_stb_ok={}",
            amax == amax_ref,
            fma_bits_ok && dd_add_ok && dd_sq_ok && stb_ok
        ),
        e_b1,
        DENSE_TOL,
        amax == amax_ref && fma_bits_ok && dd_add_ok && dd_sq_ok && stb_ok,
    );

    if runner.bench_enabled() {
        let x_f = col_to_faer_mat(x.as_slice());
        let y_f = col_to_faer_mat(y.as_slice());
        let mut out_f = faer::Mat::<f64>::zeros(n, 1);
        let (t_ls, t_f) = pair(
            1,
            6,
            32,
            || {
                let r1 = blas::weighted_dot(x.as_slice(), y.as_slice(), w.as_slice())
                    .map_err(|e| e.to_string())?;
                let r2 = blas::dot_f32(&xf32, &yf32).map_err(|e| e.to_string())?;
                let r3 = blas::sum(x.as_slice()).map_err(|e| e.to_string())?;
                let r4 = blas::asum(x.as_slice()).map_err(|e| e.to_string())?;
                let r5 = blas::nrm2(x.as_slice()).map_err(|e| e.to_string())?;
                let r6 = blas::sum_f32_to_f64(&xf32).map_err(|e| e.to_string())?;
                y_axpy_f32.copy_from_slice(y.as_slice());
                blas::axpy_f32_to_f64(2.25, &xf32, &mut y_axpy_f32).map_err(|e| e.to_string())?;
                y_axpy.copy_from_slice(y.as_slice());
                blas::axpy(2.25, x.as_slice(), &mut y_axpy).map_err(|e| e.to_string())?;
                blas::scal(-1.5, &mut y_axpy);
                blas::vec_add_in_place(&mut va_ip, y.as_slice()).map_err(|e| e.to_string())?;
                blas::vec_sub_in_place(&mut vs_ip, y.as_slice()).map_err(|e| e.to_string())?;
                blas::vec_add_into(&mut va_in, x.as_slice(), y.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::vec_sub_into(&mut vs_in, x.as_slice(), y.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::scale_into(&mut dst, -1.5, x.as_slice()).map_err(|e| e.to_string())?;
                blas::hadamard_mul_into(&mut had, x.as_slice(), y.as_slice())
                    .map_err(|e| e.to_string())?;
                let am = blas::argmax_abs(x.as_slice()).map_err(|e| e.to_string())?;
                blas::xpby(x.as_slice(), -0.5, &mut y_xpby).map_err(|e| e.to_string())?;
                blas::widen_f32_to_f64(&xf32, &mut widened).map_err(|e| e.to_string())?;
                blas::transpose_tile_col_to_row(src_cm.as_ref(), dst_rm.as_mut())
                    .map_err(|e| e.to_string())?;
                blas::transpose_tile_row_to_col(dst_rm.as_ref(), dst_cm.as_mut())
                    .map_err(|e| e.to_string())?;
                blas::transpose_tile_col_to_row_widening(src_f32_cm.as_ref(), dst_w_rm.as_mut())
                    .map_err(|e| e.to_string())?;
                blas::transpose_tile_row_to_col_widening(src_f32_rm.as_ref(), dst_w_cm.as_mut())
                    .map_err(|e| e.to_string())?;
                let r_dg =
                    blas::dot_gradual(black_box(xs), black_box(ys)).map_err(|e| e.to_string())?;
                let r_fma = blas::with_fma(
                    #[inline(always)]
                    || {
                        xs.iter()
                            .zip(ys.iter())
                            .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc))
                    },
                );
                let r_simd = blas::with_simd(
                    #[inline(always)]
                    || {
                        xs.iter()
                            .zip(ys.iter())
                            .fold(0.0_f64, |acc, (&a, &b)| a.mul_add(b, acc))
                    },
                );
                dd_hi.fill(0.0);
                dd_lo.fill(0.0);
                blas::dd_add_lanes_in_place(&mut dd_hi, &mut dd_lo, xs)
                    .map_err(|e| e.to_string())?;
                dds_hi.fill(0.0);
                dds_lo.fill(0.0);
                ddq_hi.fill(0.0);
                ddq_lo.fill(0.0);
                blas::dd_add_sq_lanes_in_place(
                    &mut dds_hi,
                    &mut dds_lo,
                    &mut ddq_hi,
                    &mut ddq_lo,
                    xs,
                )
                .map_err(|e| e.to_string())?;
                blas::pack_row_major_to_stb_tile::<4>(
                    &stb_src, stb_nrows, stb_stride, 1, 3, stb_pad, &mut tile4,
                )
                .map_err(|e| e.to_string())?;
                blas::unpack_stb_tile_to_row_major::<4>(
                    &tile4,
                    stb_nrows,
                    &mut stb_dst,
                    stb_stride,
                    1,
                    3,
                )
                .map_err(|e| e.to_string())?;
                blas::pack_row_major_to_stb_tile::<8>(
                    &stb_src, stb_nrows, stb_stride, 5, 8, stb_pad, &mut tile8,
                )
                .map_err(|e| e.to_string())?;
                blas::unpack_stb_tile_to_row_major::<8>(
                    &tile8,
                    stb_nrows,
                    &mut stb_dst,
                    stb_stride,
                    5,
                    8,
                )
                .map_err(|e| e.to_string())?;
                blas::pack_row_major_to_stb_tile::<16>(
                    &stb_src,
                    stb_nrows,
                    stb_stride,
                    3,
                    13,
                    stb_pad,
                    &mut tile16,
                )
                .map_err(|e| e.to_string())?;
                blas::unpack_stb_tile_to_row_major::<16>(
                    &tile16,
                    stb_nrows,
                    &mut stb_dst,
                    stb_stride,
                    3,
                    13,
                )
                .map_err(|e| e.to_string())?;
                black_box((
                    r1,
                    r2,
                    r3,
                    r4,
                    r5,
                    r6,
                    r_dg,
                    r_fma,
                    r_simd,
                    am,
                    &y_axpy_f32,
                    &y_axpy,
                    &dst,
                    &had,
                    &widened,
                    &dst_cm,
                    &dst_w_cm,
                    &dd_hi,
                    &ddq_hi,
                    &stb_dst,
                ));
                Ok(())
            },
            || {
                faer::zip!(&mut out_f, &x_f, &y_f)
                    .for_each(|faer::unzip!(d, a, b)| *d = 2.25 * *a + *b);
                let s = x_f.col(0).transpose() * y_f.col(0);
                black_box((s, &out_f));
                Ok(())
            },
        )?;
        runner.record_bench(
            "blas BLAS-1 & tile transposes n=512",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_blas2_and_low_rank(runner: &mut CovRunner) -> Result<(), String> {
    let n = 48;
    let m = 56;
    let a = gen_dense(m, n, 7110);
    let sym = gen_symmetric(n, 7111);
    let spd = gen_spd(n, 7112);
    let chol = linearspan::Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let l = chol.lower_factor();
    let u = Mat::from_fn(n, n, |i, j| if i <= j { l[(j, i)] } else { 0.0 });
    let l_unit = Mat::from_fn(n, n, |i, j| {
        if i == j {
            1.0
        } else if i > j {
            l[(i, j)]
        } else {
            0.0
        }
    });
    let x = gen_col(n, 7113);
    let y_m = gen_col(m, 7114);
    let y_n = gen_col(n, 7115);

    let a_f = ls_to_faer(a.as_ref());
    let sym_f = ls_to_faer(sym.as_ref());
    let l_f = ls_to_faer(l);
    let u_f = ls_to_faer(u.as_ref());
    let lu_f = ls_to_faer(l_unit.as_ref());
    let x_f = col_to_faer_mat(x.as_slice());
    let ym_f = col_to_faer_mat(y_m.as_slice());
    let yn_f = col_to_faer_mat(y_n.as_slice());

    // gemv, gemv_t, gemv_t_into, gemv[_t]_gradual_into, compensated_gemv[_t]_into.
    let g1 = blas::gemv(a.as_ref(), x.as_slice()).map_err(|e| e.to_string())?;
    let mut gg1 = vec![0.0; m];
    blas::gemv_gradual_into(0.0, &mut gg1, 1.0, a.as_ref(), x.as_slice())
        .map_err(|e| e.to_string())?;
    let gt1 = blas::gemv_t(a.as_ref(), y_m.as_slice()).map_err(|e| e.to_string())?;
    let mut gt2 = vec![0.0; n];
    blas::gemv_t_into(0.0, &mut gt2, 1.0, a.as_ref(), y_m.as_slice()).map_err(|e| e.to_string())?;
    let mut ggt1 = vec![0.0; n];
    blas::gemv_t_gradual_into(0.0, &mut ggt1, 1.0, a.as_ref(), y_m.as_slice())
        .map_err(|e| e.to_string())?;
    let mut cg1 = vec![0.0; m];
    blas::compensated_gemv_into(0.0, &mut cg1, 1.0, a.as_ref(), x.as_slice())
        .map_err(|e| e.to_string())?;
    let mut cgt1 = vec![0.0; n];
    blas::compensated_gemv_t_into(0.0, &mut cgt1, 1.0, a.as_ref(), y_m.as_slice())
        .map_err(|e| e.to_string())?;
    let ref_ax = col_from_faer(&(&a_f * &x_f));
    let ref_aty = col_from_faer(&(a_f.transpose() * &ym_f));

    // symv_into, ger_into, syr_into, syr2_into.
    let mut sy = vec![0.0; n];
    blas::symv_into(0.0, &mut sy, 1.0, sym.as_ref(), x.as_slice()).map_err(|e| e.to_string())?;
    let mut csy = vec![0.0; n];
    blas::compensated_symv_lower_into(0.0, &mut csy, 1.0, sym.as_ref(), x.as_slice())
        .map_err(|e| e.to_string())?;
    let ref_symv = col_from_faer(&(&sym_f * &x_f));

    let mut gmat = a.clone();
    blas::ger_into(0.5, y_m.as_slice(), x.as_slice(), gmat.as_mut()).map_err(|e| e.to_string())?;
    let ref_ger = &a_f + faer::Scale(0.5) * (&ym_f * x_f.transpose());

    let mut s1 = sym.clone();
    blas::syr_into(1.0, s1.as_mut(), 0.5, x.as_slice()).map_err(|e| e.to_string())?;
    let ref_syr = &sym_f + faer::Scale(0.5) * (&x_f * x_f.transpose());
    let mut s2 = sym.clone();
    blas::syr2_into(1.0, s2.as_mut(), 0.25, x.as_slice(), y_n.as_slice())
        .map_err(|e| e.to_string())?;
    let ref_syr2 = &sym_f + faer::Scale(0.25) * (&x_f * yn_f.transpose() + &yn_f * x_f.transpose());

    // trmv_lower[_t]_in_place & all 5 trsv_*_in_place.
    let mut tm1 = x.as_slice().to_vec();
    blas::trmv_lower_in_place(l, &mut tm1).map_err(|e| e.to_string())?;
    let ref_tm1 = col_from_faer(&(&l_f * &x_f));
    let mut tm2 = x.as_slice().to_vec();
    blas::trmv_lower_t_in_place(l, &mut tm2).map_err(|e| e.to_string())?;
    let ref_tm2 = col_from_faer(&(l_f.transpose() * &x_f));

    let mut ts_l = x.as_slice().to_vec();
    blas::trsv_lower_in_place(l, &mut ts_l).map_err(|e| e.to_string())?;
    let mut ts_lf = x_f.clone();
    solve_lower_triangular_in_place(l_f.as_ref(), ts_lf.as_mut(), faer::Par::Seq);

    let mut ts_ul = x.as_slice().to_vec();
    blas::trsv_unit_lower_in_place(l_unit.as_ref(), &mut ts_ul).map_err(|e| e.to_string())?;
    let mut ts_ulf = x_f.clone();
    solve_unit_lower_triangular_in_place(lu_f.as_ref(), ts_ulf.as_mut(), faer::Par::Seq);

    let mut ts_lt = x.as_slice().to_vec();
    blas::trsv_lower_t_in_place(l, &mut ts_lt).map_err(|e| e.to_string())?;
    let mut ts_ltf = x_f.clone();
    solve_upper_triangular_in_place(l_f.as_ref().transpose(), ts_ltf.as_mut(), faer::Par::Seq);

    let mut ts_u = x.as_slice().to_vec();
    blas::trsv_upper_in_place(u.as_ref(), &mut ts_u).map_err(|e| e.to_string())?;
    let mut ts_uf = x_f.clone();
    solve_upper_triangular_in_place(u_f.as_ref(), ts_uf.as_mut(), faer::Par::Seq);

    let mut ts_ut = x.as_slice().to_vec();
    blas::trsv_upper_t_in_place(u.as_ref(), &mut ts_ut).map_err(|e| e.to_string())?;
    let mut ts_utf = x_f.clone();
    solve_lower_triangular_in_place(u_f.as_ref().transpose(), ts_utf.as_mut(), faer::Par::Seq);

    // Compare lower triangle for syr/syr2 (syr_into updates lower triangle and mirrors).
    let lower_diff = |ls: &Mat<f64>, rf: &faer::Mat<f64>| -> f64 {
        let mut e2 = 0.0;
        let mut n2 = 0.0;
        for j in 0..n {
            for i in j..n {
                let d = ls[(i, j)] - rf[(i, j)];
                e2 += d * d;
                n2 += rf[(i, j)] * rf[(i, j)];
            }
        }
        (e2 / n2).sqrt()
    };

    let e_b2 = rel_vec_diff(g1.as_slice(), &ref_ax)
        .max(rel_vec_diff(&gg1, &ref_ax))
        .max(rel_vec_diff(&cg1, &ref_ax))
        .max(rel_vec_diff(gt1.as_slice(), &ref_aty))
        .max(rel_vec_diff(&gt2, &ref_aty))
        .max(rel_vec_diff(&ggt1, &ref_aty))
        .max(rel_vec_diff(&cgt1, &ref_aty))
        .max(rel_vec_diff(&sy, &ref_symv))
        .max(rel_vec_diff(&csy, &ref_symv))
        .max(rel_frob_diff_ls_vs_faer(gmat.as_ref(), ref_ger.as_ref()))
        .max(lower_diff(&s1, &ref_syr))
        .max(lower_diff(&s2, &ref_syr2))
        .max(rel_vec_diff(&tm1, &ref_tm1))
        .max(rel_vec_diff(&tm2, &ref_tm2))
        .max(rel_vec_diff(&ts_l, &col_from_faer(&ts_lf)))
        .max(rel_vec_diff(&ts_ul, &col_from_faer(&ts_ulf)))
        .max(rel_vec_diff(&ts_lt, &col_from_faer(&ts_ltf)))
        .max(rel_vec_diff(&ts_u, &col_from_faer(&ts_uf)))
        .max(rel_vec_diff(&ts_ut, &col_from_faer(&ts_utf)));

    check_tol("BLAS-2 all kernels", e_b2, DENSE_TOL)?;
    runner.record_oracle(
        "BLAS-2 gemv/symv/ger/syr/trmv/trsv",
        format!("max_err={e_b2:.2e}"),
        e_b2,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let diag_v: Vec<f64> = (0..n).map(|i| 1.5 + i as f64 * 0.05).collect();
        let lr_b = gen_dense(8, n, 7119);
        let mut y_out_f = faer::Mat::<f64>::zeros(m, 1);
        let (t_ls, t_f) = pair(
            1,
            6,
            8,
            || {
                let r1 = blas::gemv(a.as_ref(), x.as_slice()).map_err(|e| e.to_string())?;
                blas::gemv_gradual_into(0.0, &mut gg1, 1.0, a.as_ref(), x.as_slice())
                    .map_err(|e| e.to_string())?;
                let r2 = blas::gemv_t(a.as_ref(), y_m.as_slice()).map_err(|e| e.to_string())?;
                blas::gemv_t_into(0.0, &mut gt2, 1.0, a.as_ref(), y_m.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::gemv_t_gradual_into(0.0, &mut ggt1, 1.0, a.as_ref(), y_m.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::compensated_gemv_into(0.0, &mut cg1, 1.0, a.as_ref(), x.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::compensated_gemv_t_into(0.0, &mut cgt1, 1.0, a.as_ref(), y_m.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::symv_into(0.0, &mut sy, 1.0, sym.as_ref(), x.as_slice())
                    .map_err(|e| e.to_string())?;
                blas::compensated_symv_lower_into(0.0, &mut csy, 1.0, sym.as_ref(), x.as_slice())
                    .map_err(|e| e.to_string())?;
                gmat.as_mut()
                    .copy_from(a.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::ger_into(0.5, y_m.as_slice(), x.as_slice(), gmat.as_mut())
                    .map_err(|e| e.to_string())?;
                s1.as_mut()
                    .copy_from(sym.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::syr_into(1.0, s1.as_mut(), 0.5, x.as_slice()).map_err(|e| e.to_string())?;
                s2.as_mut()
                    .copy_from(sym.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::syr2_into(1.0, s2.as_mut(), 0.25, x.as_slice(), y_n.as_slice())
                    .map_err(|e| e.to_string())?;
                tm1.copy_from_slice(x.as_slice());
                blas::trmv_lower_in_place(l, &mut tm1).map_err(|e| e.to_string())?;
                tm2.copy_from_slice(x.as_slice());
                blas::trmv_lower_t_in_place(l, &mut tm2).map_err(|e| e.to_string())?;
                ts_l.copy_from_slice(x.as_slice());
                blas::trsv_lower_in_place(l, &mut ts_l).map_err(|e| e.to_string())?;
                ts_ul.copy_from_slice(x.as_slice());
                blas::trsv_unit_lower_in_place(l_unit.as_ref(), &mut ts_ul)
                    .map_err(|e| e.to_string())?;
                ts_lt.copy_from_slice(x.as_slice());
                blas::trsv_lower_t_in_place(l, &mut ts_lt).map_err(|e| e.to_string())?;
                ts_u.copy_from_slice(x.as_slice());
                blas::trsv_upper_in_place(u.as_ref(), &mut ts_u).map_err(|e| e.to_string())?;
                ts_ut.copy_from_slice(x.as_slice());
                blas::trsv_upper_t_in_place(u.as_ref(), &mut ts_ut).map_err(|e| e.to_string())?;
                let op1 = LowRankPlusDiag::with_diag(0.5, lr_b.as_ref(), &diag_v)
                    .map_err(|e| e.to_string())?;
                let op2 = LowRankPlusDiag::with_scalar_diag(0.5, lr_b.as_ref(), 2.0)
                    .map_err(|e| e.to_string())?;
                let lm = op1.matvec(x.as_slice()).map_err(|e| e.to_string())?;
                let lq = op2.quad_form(x.as_slice()).map_err(|e| e.to_string())?;
                black_box((
                    r1, r2, lm, lq, &gg1, &ggt1, &gt2, &cg1, &sy, &gmat, &s1, &s2, &ts_ut,
                ));
                Ok(())
            },
            || {
                faer_matmul::matmul(
                    &mut y_out_f,
                    Accum::Replace,
                    &a_f,
                    &x_f,
                    1.0,
                    faer::Par::Seq,
                );
                ts_lf.copy_from(&x_f);
                solve_lower_triangular_in_place(l_f.as_ref(), ts_lf.as_mut(), faer::Par::Seq);
                black_box((&y_out_f, &ts_lf));
                Ok(())
            },
        )?;
        runner.record_bench(
            "blas BLAS-2 & LowRankPlusDiag n=48",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_blas3_transforms_and_matops(runner: &mut CovRunner) -> Result<(), String> {
    let n = 48;
    let k = 12;
    let a = gen_dense(n, n, 7120);
    let b = gen_dense(n, n, 7121);
    let spd = gen_spd(n, 7122);
    let chol = linearspan::Cholesky::factor(spd.as_ref()).map_err(|e| e.to_string())?;
    let l = chol.lower_factor();
    let u = Mat::from_fn(n, n, |i, j| if i <= j { l[(j, i)] } else { 0.0 });
    let l_unit = Mat::from_fn(n, n, |i, j| {
        if i == j {
            1.0
        } else if i > j {
            l[(i, j)]
        } else {
            0.0
        }
    });
    let rhs = gen_dense(n, k, 7123);
    let rhs_r = gen_dense(k, n, 7124);

    let a_f = ls_to_faer(a.as_ref());
    let b_f = ls_to_faer(b.as_ref());
    let l_f = ls_to_faer(l);
    let u_f = ls_to_faer(u.as_ref());
    let lu_f = ls_to_faer(l_unit.as_ref());
    let rhs_f = ls_to_faer(rhs.as_ref());
    let rhs_rf = ls_to_faer(rhs_r.as_ref());

    let mut ws = Workspace::new();

    // gemm_into_with_frame, syrk_lower_into[_with_frame], syr2k_lower_into, symmetrize_in_place, trace.
    let gbytes = gemm_workspace_bytes(n, n, n, Par::Seq).map_err(|e| e.to_string())?;
    let mut c_frame = Mat::zeros(n, n);
    {
        let frame = ws.try_scope(gbytes).map_err(|e| e.to_string())?;
        gemm_into_with_frame(
            0.0,
            c_frame.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            frame,
        )
        .map_err(|e| e.to_string())?;
    }
    let ab_f = &a_f * &b_f;

    let gt_bytes = blas::gemmt_workspace_bytes(n, n, Par::Seq).map_err(|e| e.to_string())?;
    let mut gt_lo1 = Mat::zeros(n, n);
    blas::gemmt_lower_into(
        0.0,
        gt_lo1.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    let mut gt_lo2 = Mat::zeros(n, n);
    {
        let frame = ws.try_scope(gt_bytes).map_err(|e| e.to_string())?;
        blas::gemmt_lower_into_with_frame(
            0.0,
            gt_lo2.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            frame,
        )
        .map_err(|e| e.to_string())?;
    }
    let mut gt_up1 = Mat::zeros(n, n);
    blas::gemmt_upper_into(
        0.0,
        gt_up1.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    let mut gt_up2 = Mat::zeros(n, n);
    {
        let frame = ws.try_scope(gt_bytes).map_err(|e| e.to_string())?;
        blas::gemmt_upper_into_with_frame(
            0.0,
            gt_up2.as_mut(),
            1.0,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            frame,
        )
        .map_err(|e| e.to_string())?;
    }
    let ab_lo_ref = Mat::from_fn(n, n, |i, j| if i >= j { ab_f[(i, j)] } else { 0.0 });
    let ab_up_ref = Mat::from_fn(n, n, |i, j| if i <= j { ab_f[(i, j)] } else { 0.0 });

    let mut sl1 = Mat::zeros(n, n);
    syrk_lower_into(0.0, sl1.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let sl_bytes = syrk_lower_workspace_bytes(n, n, Par::Seq).map_err(|e| e.to_string())?;
    let mut sl2 = Mat::zeros(n, n);
    {
        let frame = ws.try_scope(sl_bytes).map_err(|e| e.to_string())?;
        syrk_lower_into_with_frame(0.0, sl2.as_mut(), 1.0, a.as_ref(), Par::Seq, frame)
            .map_err(|e| e.to_string())?;
    }
    let gx_bytes = blas::gram_xtx_workspace_bytes(n, n, Par::Seq).map_err(|e| e.to_string())?;
    let mut gx_frame = Mat::zeros(n, n);
    {
        let frame = ws.try_scope(gx_bytes).map_err(|e| e.to_string())?;
        blas::gram_xtx_into_with_frame(gx_frame.as_mut(), a.as_ref(), Par::Seq, frame)
            .map_err(|e| e.to_string())?;
    }
    check_sym("gram_xtx_into_with_frame", gx_frame.as_ref())?;
    let ata_f = a_f.transpose() * &a_f;
    blas::mirror_lower_to_upper_in_place(sl1.as_mut()).map_err(|e| e.to_string())?;
    blas::mirror_lower_to_upper_in_place(sl2.as_mut()).map_err(|e| e.to_string())?;
    let aat_f = &a_f * a_f.transpose();

    let mut s2k = Mat::zeros(n, n);
    syr2k_lower_into(
        0.0,
        s2k.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    blas::mirror_lower_to_upper_in_place(s2k.as_mut()).map_err(|e| e.to_string())?;
    let s2k_ref = &a_f * b_f.transpose() + &b_f * a_f.transpose();

    let mut sym_m = a.clone();
    blas::symmetrize_in_place(sym_m.as_mut()).map_err(|e| e.to_string())?;
    check_sym("symmetrize_in_place", sym_m.as_ref())?;
    let sym_ref = faer::Scale(0.5) * (&a_f + a_f.transpose());

    let tr_ls = blas::trace(a.as_ref()).map_err(|e| e.to_string())?;
    let tr_ref: f64 = (0..n).map(|i| a[(i, i)]).sum();

    // TRMM in-place variants & remaining 5 TRSM variants.
    let mut tm_l = rhs.clone();
    blas::trmm_lower_left_in_place(l, tm_l.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tm_r = rhs_r.clone();
    blas::trmm_lower_t_right_in_place(l, tm_r.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tm_ll = Mat::from_fn(n, n, |i, j| if i >= j { l[(i, j)] } else { 0.0 });
    blas::trmm_lower_lower_in_place(l, tm_ll.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;

    let mut tr_ul = rhs.clone();
    blas::trsm_unit_lower_left_in_place(l_unit.as_ref(), tr_ul.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tr_ul_f = rhs_f.clone();
    solve_unit_lower_triangular_in_place(lu_f.as_ref(), tr_ul_f.as_mut(), faer::Par::Seq);

    let mut tr_lt = rhs.clone();
    blas::trsm_lower_t_left_in_place(l, tr_lt.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tr_lt_f = rhs_f.clone();
    solve_upper_triangular_in_place(l_f.as_ref().transpose(), tr_lt_f.as_mut(), faer::Par::Seq);

    let mut tr_u = rhs.clone();
    blas::trsm_upper_left_in_place(u.as_ref(), tr_u.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tr_u_f = rhs_f.clone();
    solve_upper_triangular_in_place(u_f.as_ref(), tr_u_f.as_mut(), faer::Par::Seq);

    let mut tr_ut = rhs.clone();
    blas::trsm_upper_t_left_in_place(u.as_ref(), tr_ut.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tr_ut_f = rhs_f.clone();
    solve_lower_triangular_in_place(u_f.as_ref().transpose(), tr_ut_f.as_mut(), faer::Par::Seq);

    let mut tr_ur = rhs_r.clone();
    blas::trsm_upper_right_in_place(u.as_ref(), tr_ur.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    let mut tr_ur_f = rhs_rf.clone();
    solve_lower_triangular_in_place(
        u_f.as_ref().transpose(),
        tr_ur_f.as_mut().transpose_mut(),
        faer::Par::Seq,
    );

    // Givens & Householder primitives.
    let (cg, sg, rg) = blas::givens_rotation(3.0, 4.0);
    let (gx, gy) = apply_givens_pair(cg, sg, 3.0, 4.0);
    let mut gmat = a.clone();
    blas::apply_givens_rows(gmat.as_mut(), 0, 1, cg, sg).map_err(|e| e.to_string())?;
    blas::apply_givens_rows(gmat.as_mut(), 0, 1, cg, -sg).map_err(|e| e.to_string())?;
    blas::apply_givens_cols(gmat.as_mut(), 0, 1, cg, sg).map_err(|e| e.to_string())?;
    blas::apply_givens_cols(gmat.as_mut(), 0, 1, cg, -sg).map_err(|e| e.to_string())?;

    let mut hcol = vec![3.0, 4.0, 0.0, 0.0];
    let (h_beta, h_tau) = blas::householder_reflector(&mut hcol);
    let mut v_blk = Mat::zeros(16, 4);
    let mut taus = vec![0.0; 4];
    for j in 0..4 {
        let mut col: Vec<f64> = (j..16).map(|i| a[(i, j)]).collect();
        let (_, tau) = blas::householder_reflector(&mut col);
        taus[j] = tau;
        v_blk[(j, j)] = 1.0;
        for i in (j + 1)..16 {
            v_blk[(i, j)] = col[i - j];
        }
    }
    let mut t_blk = Mat::zeros(4, 4);
    blas::build_block_householder_t(v_blk.as_ref(), &taus, t_blk.as_mut(), &mut ws)
        .map_err(|e| e.to_string())?;
    let c_orig = gen_dense(16, 8, 7129);
    let mut c_hh = c_orig.clone();
    blas::apply_block_householder_left_in_place(
        v_blk.as_ref(),
        t_blk.as_ref(),
        c_hh.as_mut(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;
    blas::apply_block_householder_transpose_left_in_place(
        v_blk.as_ref(),
        t_blk.as_ref(),
        c_hh.as_mut(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;

    // mat_ops: mat_add, mat_sub[_into], mat_scal_in_place, mirror_upper_to_lower, frobenius_inner.
    let m_add = blas::mat_add(a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
    let m_sub = blas::mat_sub(a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
    let mut m_sub_in = Mat::zeros(n, n);
    blas::mat_sub_into(m_sub_in.as_mut(), a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
    let mut m_sc = a.clone();
    blas::mat_scal_in_place(2.5, m_sc.as_mut()).map_err(|e| e.to_string())?;
    let mut mir_u = u.clone();
    blas::mirror_upper_to_lower_in_place(mir_u.as_mut()).map_err(|e| e.to_string())?;
    check_sym("mirror_upper_to_lower_in_place", mir_u.as_ref())?;
    let finn = blas::frobenius_inner(a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
    let (a_ref, b_ref) = (a.as_ref(), b.as_ref());
    let finn_ref: f64 = (0..n)
        .flat_map(|j| (0..n).map(move |i| a_ref[(i, j)] * b_ref[(i, j)]))
        .sum();

    let e_b3 = rel_frob_diff_ls_vs_faer(c_frame.as_ref(), ab_f.as_ref())
        .max(rel_frob_diff_ls(gt_lo1.as_ref(), ab_lo_ref.as_ref()))
        .max(rel_frob_diff_ls(gt_lo2.as_ref(), ab_lo_ref.as_ref()))
        .max(rel_frob_diff_ls(gt_up1.as_ref(), ab_up_ref.as_ref()))
        .max(rel_frob_diff_ls(gt_up2.as_ref(), ab_up_ref.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(sl1.as_ref(), aat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(sl2.as_ref(), aat_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(gx_frame.as_ref(), ata_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(s2k.as_ref(), s2k_ref.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(sym_m.as_ref(), sym_ref.as_ref()))
        .max(rel_scalar(tr_ls, tr_ref))
        .max(rel_frob_diff_ls_vs_faer(
            tm_l.as_ref(),
            (&l_f * &rhs_f).as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            tm_r.as_ref(),
            (&rhs_rf * l_f.transpose()).as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            tm_ll.as_ref(),
            (&l_f * &l_f).as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(tr_ul.as_ref(), tr_ul_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(tr_lt.as_ref(), tr_lt_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(tr_u.as_ref(), tr_u_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(tr_ut.as_ref(), tr_ut_f.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(tr_ur.as_ref(), tr_ur_f.as_ref()))
        .max((rg - 5.0).abs())
        .max((gx - 5.0).abs())
        .max(gy.abs())
        .max((h_beta.abs() - 5.0).abs())
        .max(if h_tau > 0.0 && h_tau <= 2.0 {
            0.0
        } else {
            f64::INFINITY
        })
        .max(rel_frob_diff_ls(gmat.as_ref(), a.as_ref()))
        .max(rel_frob_diff_ls(c_hh.as_ref(), c_orig.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            m_add.as_ref(),
            (&a_f + &b_f).as_ref(),
        ))
        .max(rel_frob_diff_ls_vs_faer(
            m_sub.as_ref(),
            (&a_f - &b_f).as_ref(),
        ))
        .max(rel_frob_diff_ls(m_sub_in.as_ref(), m_sub.as_ref()))
        .max(rel_frob_diff_ls_vs_faer(
            m_sc.as_ref(),
            (faer::Scale(2.5) * &a_f).as_ref(),
        ))
        .max(rel_scalar(finn, finn_ref));

    check_tol("BLAS-3/Givens/Householder/mat_ops", e_b3, DENSE_TOL)?;
    runner.record_oracle(
        "BLAS-3, Givens, Householder & mat_ops",
        format!("max_err={e_b3:.2e}"),
        e_b3,
        DENSE_TOL,
        true,
    );

    if runner.bench_enabled() {
        let mut c_out_f = faer::Mat::<f64>::zeros(n, n);
        let (t_ls, t_f) = pair(
            1,
            6,
            4,
            || {
                {
                    let frame = ws.try_scope(gbytes).map_err(|e| e.to_string())?;
                    gemm_into_with_frame(
                        0.0,
                        c_frame.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        frame,
                    )
                    .map_err(|e| e.to_string())?;
                }
                blas::gemmt_lower_into(
                    0.0,
                    gt_lo1.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                {
                    let frame = ws.try_scope(gt_bytes).map_err(|e| e.to_string())?;
                    blas::gemmt_lower_into_with_frame(
                        0.0,
                        gt_lo2.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        frame,
                    )
                    .map_err(|e| e.to_string())?;
                }
                blas::gemmt_upper_into(
                    0.0,
                    gt_up1.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                {
                    let frame = ws.try_scope(gt_bytes).map_err(|e| e.to_string())?;
                    blas::gemmt_upper_into_with_frame(
                        0.0,
                        gt_up2.as_mut(),
                        1.0,
                        a.as_ref(),
                        b.as_ref(),
                        Par::Seq,
                        frame,
                    )
                    .map_err(|e| e.to_string())?;
                }
                syrk_lower_into(0.0, sl1.as_mut(), 1.0, a.as_ref(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                {
                    let frame = ws.try_scope(sl_bytes).map_err(|e| e.to_string())?;
                    syrk_lower_into_with_frame(0.0, sl2.as_mut(), 1.0, a.as_ref(), Par::Seq, frame)
                        .map_err(|e| e.to_string())?;
                }
                {
                    let frame = ws.try_scope(gx_bytes).map_err(|e| e.to_string())?;
                    blas::gram_xtx_into_with_frame(gx_frame.as_mut(), a.as_ref(), Par::Seq, frame)
                        .map_err(|e| e.to_string())?;
                }
                syr2k_lower_into(
                    0.0,
                    s2k.as_mut(),
                    1.0,
                    a.as_ref(),
                    b.as_ref(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                sym_m
                    .as_mut()
                    .copy_from(a.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::symmetrize_in_place(sym_m.as_mut()).map_err(|e| e.to_string())?;
                let tr = blas::trace(a.as_ref()).map_err(|e| e.to_string())?;
                tm_l.as_mut()
                    .copy_from(rhs.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trmm_lower_left_in_place(l, tm_l.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                tm_r.as_mut()
                    .copy_from(rhs_r.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trmm_lower_t_right_in_place(l, tm_r.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                tm_ll.as_mut().copy_from(l).map_err(|e| e.to_string())?;
                blas::trmm_lower_lower_in_place(l, tm_ll.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                tr_ul
                    .as_mut()
                    .copy_from(rhs.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_unit_lower_left_in_place(
                    l_unit.as_ref(),
                    tr_ul.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                tr_lt
                    .as_mut()
                    .copy_from(rhs.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_lower_t_left_in_place(l, tr_lt.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                tr_u.as_mut()
                    .copy_from(rhs.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_upper_left_in_place(u.as_ref(), tr_u.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                tr_ut
                    .as_mut()
                    .copy_from(rhs.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_upper_t_left_in_place(u.as_ref(), tr_ut.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                tr_ur
                    .as_mut()
                    .copy_from(rhs_r.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_upper_right_in_place(u.as_ref(), tr_ur.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                let gr = blas::givens_rotation(black_box(3.0), black_box(4.0));
                let gp = apply_givens_pair(gr.0, gr.1, 3.0, 4.0);
                blas::apply_givens_rows(gmat.as_mut(), 0, 1, gr.0, gr.1)
                    .map_err(|e| e.to_string())?;
                blas::apply_givens_cols(gmat.as_mut(), 0, 1, gr.0, gr.1)
                    .map_err(|e| e.to_string())?;
                hcol.copy_from_slice(&[3.0, 4.0, 0.0, 0.0]);
                let hr = blas::householder_reflector(&mut hcol);
                blas::build_block_householder_t(v_blk.as_ref(), &taus, t_blk.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                blas::apply_block_householder_left_in_place(
                    v_blk.as_ref(),
                    t_blk.as_ref(),
                    c_hh.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                blas::apply_block_householder_transpose_left_in_place(
                    v_blk.as_ref(),
                    t_blk.as_ref(),
                    c_hh.as_mut(),
                    Par::Seq,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                let ma = blas::mat_add(a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
                let ms = blas::mat_sub(a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
                blas::mat_sub_into(m_sub_in.as_mut(), a.as_ref(), b.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::mat_scal_in_place(1.0, m_sc.as_mut()).map_err(|e| e.to_string())?;
                blas::mirror_lower_to_upper_in_place(sl1.as_mut()).map_err(|e| e.to_string())?;
                blas::mirror_upper_to_lower_in_place(mir_u.as_mut()).map_err(|e| e.to_string())?;
                let fi =
                    blas::frobenius_inner(a.as_ref(), b.as_ref()).map_err(|e| e.to_string())?;
                black_box((
                    tr, gp, hr, ma, ms, fi, &c_frame, &gx_frame, &s2k, &tm_ll, &tr_ur, &c_hh,
                ));
                Ok(())
            },
            || {
                faer_matmul::matmul(
                    &mut c_out_f,
                    Accum::Replace,
                    &a_f,
                    &b_f,
                    1.0,
                    faer::Par::Seq,
                );
                faer_tri::matmul(
                    &mut c_out_f,
                    faer_tri::BlockStructure::TriangularLower,
                    Accum::Replace,
                    &a_f,
                    faer_tri::BlockStructure::Rectangular,
                    a_f.transpose(),
                    faer_tri::BlockStructure::Rectangular,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&c_out_f);
                Ok(())
            },
        )?;
        runner.record_bench(
            "blas BLAS-3, Givens, Householder & mat_ops n=48",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_validated_blas(runner: &mut CovRunner) -> Result<(), String> {
    let (m, n, k) = (56, 32, 24);
    let a = gen_dense(m, n, 7130);
    let b = gen_dense(n, k, 7131);
    let x = gen_col(n, 7132);
    let weights: Vec<f64> = (0..m).map(|i| 0.5 + (i % 7) as f64 * 0.25).collect();

    let a_owned = ValidatedMat::new(a.clone()).map_err(|e| e.to_string())?;
    let a_val = ValidatedMatRef::new(a.as_ref()).map_err(|e| e.to_string())?;
    let b_val = ValidatedMatRef::new(b.as_ref()).map_err(|e| e.to_string())?;
    if a_owned.as_validated_ref() != a_val {
        return Err("ValidatedMat::as_validated_ref mismatch".to_owned());
    }

    let mut y_v = vec![0.0; m];
    let mut y_vg = vec![0.0; m];
    let mut y_ref = vec![0.0; m];
    a_val
        .gemv_into(0.0, &mut y_v, 1.0, x.as_slice())
        .map_err(|e| e.to_string())?;
    a_val
        .gemv_gradual_into(0.0, &mut y_vg, 1.0, x.as_slice())
        .map_err(|e| e.to_string())?;
    blas::gemv_into(0.0, &mut y_ref, 1.0, a.as_ref(), x.as_slice()).map_err(|e| e.to_string())?;

    let mut ws = Workspace::new();
    let g_bytes = gemm_workspace_bytes(m, k, n, Par::Seq).map_err(|e| e.to_string())?;
    let gx_bytes = blas::gram_xtx_workspace_bytes(m, n, Par::Seq).map_err(|e| e.to_string())?;
    let mut f_ws = Workspace::with_capacity_bytes(g_bytes.max(gx_bytes).max(1024))
        .map_err(|e| e.to_string())?;

    let mut c_v = Mat::zeros(m, k);
    let mut c_vf = Mat::zeros(m, k);
    let mut c_ref = Mat::zeros(m, k);
    a_val
        .gemm_into(0.0, c_v.as_mut(), 1.0, b_val, Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    a_val
        .gemm_into_with_frame(0.0, c_vf.as_mut(), 1.0, b_val, Par::Seq, f_ws.scope())
        .map_err(|e| e.to_string())?;
    blas::gemm_into(
        0.0,
        c_ref.as_mut(),
        1.0,
        a.as_ref(),
        b.as_ref(),
        Par::Seq,
        &mut ws,
    )
    .map_err(|e| e.to_string())?;

    let mut gx_v = Mat::zeros(n, n);
    let mut gx_vf = Mat::zeros(n, n);
    let mut gx_ref = Mat::zeros(n, n);
    a_val
        .gram_xtx_into(gx_v.as_mut(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    a_val
        .gram_xtx_into_with_frame(gx_vf.as_mut(), Par::Seq, f_ws.scope())
        .map_err(|e| e.to_string())?;
    blas::gram_xtx_into(gx_ref.as_mut(), a.as_ref(), Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;

    let mut gxw_v = Mat::zeros(n, n);
    let mut gxw_ref = Mat::zeros(n, n);
    a_val
        .gram_xtwx_into(gxw_v.as_mut(), &weights, Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;
    blas::gram_xtwx_into(gxw_ref.as_mut(), a.as_ref(), &weights, Par::Seq, &mut ws)
        .map_err(|e| e.to_string())?;

    let bits_ok = y_v
        .iter()
        .zip(&y_ref)
        .all(|(u, v)| u.to_bits() == v.to_bits())
        && y_vg
            .iter()
            .zip(&y_ref)
            .all(|(u, v)| u.to_bits() == v.to_bits())
        && c_v == c_ref
        && c_vf == c_ref
        && gx_v == gx_ref
        && gx_vf == gx_ref
        && gxw_v == gxw_ref;
    check_sym("ValidatedMatRef::gram_xtx_into", gx_v.as_ref())?;
    check_sym("ValidatedMatRef::gram_xtwx_into", gxw_v.as_ref())?;

    let a_f = ls_to_faer(a.as_ref());
    let b_f = ls_to_faer(b.as_ref());
    let c_f = &a_f * &b_f;
    let err = rel_frob_diff_ls_vs_faer(c_v.as_ref(), c_f.as_ref()).max(if bits_ok {
        0.0
    } else {
        f64::INFINITY
    });
    check_tol("ValidatedMatRef BLAS-2/3", err, DENSE_TOL)?;
    runner.record_oracle(
        "BLAS ValidatedMatRef 7 kernels",
        format!("max_err={err:.2e}, zero_ulp_bits_ok={bits_ok}"),
        err,
        DENSE_TOL,
        bits_ok,
    );

    if runner.bench_enabled() {
        let mut c_out_f = faer::Mat::<f64>::zeros(m, k);
        let (t_ls, t_f) = pair(
            1,
            6,
            8,
            || {
                a_val
                    .gemv_into(0.0, &mut y_v, 1.0, black_box(x.as_slice()))
                    .map_err(|e| e.to_string())?;
                a_val
                    .gemv_gradual_into(0.0, &mut y_vg, 1.0, black_box(x.as_slice()))
                    .map_err(|e| e.to_string())?;
                a_val
                    .gemm_into(0.0, c_v.as_mut(), 1.0, b_val, Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                a_val
                    .gemm_into_with_frame(0.0, c_vf.as_mut(), 1.0, b_val, Par::Seq, f_ws.scope())
                    .map_err(|e| e.to_string())?;
                a_val
                    .gram_xtx_into(gx_v.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                a_val
                    .gram_xtx_into_with_frame(gx_vf.as_mut(), Par::Seq, f_ws.scope())
                    .map_err(|e| e.to_string())?;
                a_val
                    .gram_xtwx_into(gxw_v.as_mut(), black_box(&weights), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box((&y_v, &y_vg, &c_v, &c_vf, &gx_v, &gx_vf, &gxw_v));
                Ok(())
            },
            || {
                faer_matmul::matmul(
                    &mut c_out_f,
                    Accum::Replace,
                    &a_f,
                    &b_f,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&c_out_f);
                Ok(())
            },
        )?;
        runner.record_bench(
            "blas ValidatedMatRef 7 ops 56x32",
            t_ls,
            t_f,
            Baseline::Faer,
        );
    }
    Ok(())
}

fn run_narrow_tile_and_short_blas1(runner: &mut CovRunner) -> Result<(), String> {
    const SENTINEL: u32 = 0xDEAD_BEEF;
    let e2s = |e: linearspan::Error| e.to_string();
    let special_f32 = |i: usize| match i % 13 {
        0 => 0.0_f32,
        1 => -0.0,
        2 => f32::from_bits(1),
        3 => f32::from_bits(0x8000_0001),
        4 => f32::from_bits(0x7F80_0123),
        5 => f32::from_bits(0xFF80_0456),
        6 => f32::from_bits(0x7FC0_0123),
        7 => f32::INFINITY,
        8 => f32::NEG_INFINITY,
        _ => (i as f32) * 0.25 - 11.5,
    };
    let (h, mut tile_ok) = (64_usize, true);
    for p in [1_usize, 3, 7, 15, 16, 32, 33] {
        let rs = blas::l1d_tile_row_stride(p);
        let src: Vec<f32> = (0..h * p).map(special_f32).collect();
        let mut rm = vec![f32::from_bits(SENTINEL); h * rs + 2];
        let s_cm = MatRef::from_strided_slice(&src, h, p, 1, h).map_err(e2s)?;
        let d_rm =
            MatMut::from_strided_slice_mut(&mut rm[1..1 + h * rs], h, p, rs, 1).map_err(e2s)?;
        blas::transpose_tile_col_to_row(s_cm, d_rm).map_err(e2s)?;
        tile_ok &= rm[0].to_bits() == SENTINEL && rm[h * rs + 1].to_bits() == SENTINEL;
        for r in 0..h {
            tile_ok &= (0..p).all(|c| rm[1 + r * rs + c].to_bits() == src[r + c * h].to_bits())
                && (p..rs).all(|c| rm[1 + r * rs + c].to_bits() == SENTINEL);
        }
        let mut cm_rt = vec![f32::from_bits(SENTINEL); h * p + 2];
        let s_rm = MatRef::from_strided_slice(&rm[1..1 + h * rs], h, p, rs, 1).map_err(e2s)?;
        let d_cm =
            MatMut::from_strided_slice_mut(&mut cm_rt[1..1 + h * p], h, p, 1, h).map_err(e2s)?;
        blas::transpose_tile_row_to_col(s_rm, d_cm).map_err(e2s)?;
        tile_ok &= cm_rt[0].to_bits() == SENTINEL && cm_rt[h * p + 1].to_bits() == SENTINEL;
        tile_ok &= cm_rt[1..1 + h * p]
            .iter()
            .zip(&src)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    }
    let bits_eq = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits());
    let mut sx: Vec<f64> = (0..32).map(|i| (i as f64) * 0.375 - 4.25).collect();
    let mut sy: Vec<f64> = (0..32).map(|i| (i as f64) * -0.125 + 1.5).collect();
    sx[..4].copy_from_slice(&[0.0, 0.0, -0.0, -0.0]);
    sy[..4].copy_from_slice(&[0.0, -0.0, 0.0, -0.0]);
    let mut short_ok = true;
    for alpha in [1.0_f64, -1.0, 0.375] {
        let mut out = sy.clone();
        blas::axpy(alpha, &sx, &mut out).map_err(e2s)?;
        let want: Vec<f64> = (0..32).map(|i| alpha.mul_add(sx[i], sy[i])).collect();
        short_ok &= bits_eq(&out, &want);
    }
    let mut add_out = vec![0.0_f64; 32];
    blas::vec_add_into(&mut add_out, &sx, &sy).map_err(e2s)?;
    let add_want: Vec<f64> = (0..32).map(|i| sx[i] + sy[i]).collect();
    short_ok &= bits_eq(&add_out, &add_want);
    let mut bad_x = sx.clone();
    bad_x[31] = f64::NAN;
    let guard: Vec<f64> = (0..32).map(|i| (i as f64) + 99.25).collect();
    let (mut dst_rb, mut ip_rb, mut xpby_rb) = (guard.clone(), guard.clone(), guard.clone());
    short_ok &= blas::vec_add_into(&mut dst_rb, &bad_x, &sy).is_err() && bits_eq(&dst_rb, &guard);
    short_ok &= blas::vec_add_in_place(&mut ip_rb, &bad_x).is_err() && bits_eq(&ip_rb, &guard);
    short_ok &= blas::xpby(&bad_x, 0.5, &mut xpby_rb).is_err() && bits_eq(&xpby_rb, &guard);
    let err = [f64::INFINITY, 0.0][usize::from(tile_ok && short_ok)];
    check_tol("narrow f32 tile & short BLAS-1", err, 0.0)?;
    runner.record_oracle(
        "BLAS narrow f32 tiles & short BLAS-1",
        format!("tile_bits_ok={tile_ok}, short32_ok={short_ok}"),
        err,
        0.0,
        tile_ok && short_ok,
    );
    Ok(())
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    run_blas1_and_tiles(runner)?;
    run_narrow_tile_and_short_blas1(runner)?;
    run_blas2_and_low_rank(runner)?;
    run_blas3_transforms_and_matops(runner)?;
    run_validated_blas(runner)
}
