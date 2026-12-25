//! Regime 5: Extended v0.1.4 BLAS, dense and sparse API benchmarks.
//!
//! Every workload runs alternating paired timing against `faer 0.23.2` (or the
//! native Jacobi-PCG reference) with out-of-timer numerical validation
//! (`<= 1e-12` dense, `<= 1e-10` PCG, bitwise symmetry for symmetric outputs).

use std::hint::black_box;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor as faer_llt;
use faer::linalg::householder::{
    apply_block_householder_sequence_transpose_on_the_left_in_place_scratch,
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::triangular::{self as faer_tri, BlockStructure};
use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::qr::no_pivoting::factor as faer_qr;
use faer::linalg::solvers::Solve;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::sparse::linalg::matmul::sparse_dense_matmul;
use faer::{Accum, Side};
use linearspan::{
    AlignedVec, Cholesky, CholeskyJitterPolicy, Col, ColPivQr, Complex64, EquilibratedCholesky,
    ExactAccumulator, GenSymEig, LowRankPlusDiag, Mat, MatRef, Par, RealSchur, SymEig, UnpivotedQr,
    Workspace, blas, cholesky_packed_lower_in_place, durbin_toeplitz_into, frobenius_norm,
    merge_triangular_qr_into, packed_lower_len, solve_discrete_sylvester, solve_spd_cg_op_into,
    solve_symmetric_toeplitz_into, spmm_csr_into, spmv_csr_into,
    triangular_qr_merge_workspace_bytes, triangular_qr_panel_workspace_bytes,
    trsv_packed_lower_in_place, trsv_packed_lower_t_in_place, update_triangular_qr_panel_in_place,
};

use crate::bench::{Baseline, Table};
use crate::data::{
    build_grid_laplacian_2d, build_grid_laplacian_2d_csr, col_to_faer_mat, gen_col,
    gen_contractive, gen_dense, gen_spd, gen_spd_toeplitz_first_col, gen_symmetric, ls_to_faer,
    ortho_err, rel_frob_diff_ls, rel_frob_diff_ls_vs_faer, rel_vec_diff,
};
use crate::grid_reference as grid;
use crate::timing::pair;
use crate::timing_checks;

const DENSE_TOL: f64 = 1e-12;
const PCG_TOL: f64 = 1e-10;

fn check_tol(label: &str, metric: &str, err: f64, tol: f64) -> Result<(), String> {
    if err.is_finite() && err <= tol {
        Ok(())
    } else {
        Err(format!("{label} {metric}: {err:e} (limit {tol:e})"))
    }
}

fn check_bitwise_symmetric(label: &str, a: MatRef<'_, f64>) -> Result<(), String> {
    if a.nrows() != a.ncols() {
        return Err(format!("{label} expected square matrix"));
    }
    for j in 0..a.ncols() {
        for i in (j + 1)..a.nrows() {
            if a[(i, j)].to_bits() != a[(j, i)].to_bits() {
                return Err(format!("{label} asymmetric at ({i}, {j})"));
            }
        }
    }
    Ok(())
}

fn col_from_faer(m: &faer::Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

fn match_complex_spectra(ls: &[Complex64], faer_ev: &[(f64, f64)]) -> f64 {
    if ls.len() != faer_ev.len()
        || ls.iter().any(|c| !c.re.is_finite() || !c.im.is_finite())
        || faer_ev
            .iter()
            .any(|(re, im)| !re.is_finite() || !im.is_finite())
    {
        return f64::INFINITY;
    }
    let mut used = vec![false; faer_ev.len()];
    let mut max_dist = 0.0_f64;
    for &c in ls {
        let mut best_idx = 0usize;
        let mut best_d = f64::INFINITY;
        for (idx, &(re, im)) in faer_ev.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let d = (c.re - re).hypot(c.im - im);
            if d < best_d {
                best_d = d;
                best_idx = idx;
            }
        }
        if !best_d.is_finite() {
            return f64::INFINITY;
        }
        used[best_idx] = true;
        if best_d > max_dist {
            max_dist = best_d;
        }
    }
    max_dist
}

fn bench_blas(table: Table) -> Result<(), String> {
    // 1. trmm_lower_left & trmm_lower_t_right (128, 256, 512)
    for &(n, samples, inner) in &[(128usize, 8usize, 4usize), (256, 6, 2), (512, 6, 1)] {
        let spd = gen_spd(n, 500 + n as u64);
        let chol = Cholesky::factor_with_par(spd.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let l = chol.lower_factor();
        let z = gen_dense(n, n, 501 + n as u64);
        let l_f = ls_to_faer(l);
        let z_f = ls_to_faer(z.as_ref());

        let mut out = Mat::<f64>::zeros(n, n);
        let mut out_f = faer::Mat::<f64>::zeros(n, n);
        let mut ws = Workspace::new();
        let flops = (n * n * n) as f64;

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                blas::trmm_lower_left_into(out.as_mut(), l, z.as_ref(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&out);
                Ok(())
            },
            || {
                faer_tri::matmul(
                    &mut out_f,
                    BlockStructure::Rectangular,
                    Accum::Replace,
                    &l_f,
                    BlockStructure::TriangularLower,
                    &z_f,
                    BlockStructure::Rectangular,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&out_f);
                Ok(())
            },
        )?;
        timing_checks::product("trmm_lower_left", out.as_ref(), out_f.as_ref(), false)?;
        table.row(
            &format!("trmm_lower_left N={n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                blas::trmm_lower_t_right_into(out.as_mut(), z.as_ref(), l, Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&out);
                Ok(())
            },
            || {
                faer_tri::matmul(
                    &mut out_f,
                    BlockStructure::Rectangular,
                    Accum::Replace,
                    &z_f,
                    BlockStructure::Rectangular,
                    l_f.transpose(),
                    BlockStructure::TriangularUpper,
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&out_f);
                Ok(())
            },
        )?;
        timing_checks::product("trmm_lower_t_right", out.as_ref(), out_f.as_ref(), false)?;
        table.row(
            &format!("trmm_lower_t_right N={n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );

        // 2. trsm_lower_left & trsm_lower_t_right (128, 256, 512)
        let mut work = z.clone();
        let mut work_f = z_f.clone();
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                work.as_mut()
                    .copy_from(z.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_lower_left_in_place(l, work.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&work);
                Ok(())
            },
            || {
                work_f.copy_from(&z_f);
                solve_lower_triangular_in_place(l_f.as_ref(), work_f.as_mut(), faer::Par::Seq);
                black_box(&work_f);
                Ok(())
            },
        )?;
        check_tol(
            "trsm_lower_left",
            "vs faer",
            rel_frob_diff_ls_vs_faer(work.as_ref(), work_f.as_ref()),
            DENSE_TOL,
        )?;
        let recon = blas::gemm(l, work.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        check_tol(
            "trsm_lower_left",
            "residual",
            rel_frob_diff_ls(recon.as_ref(), z.as_ref()),
            DENSE_TOL,
        )?;
        table.row(
            &format!("trsm_lower_left N={n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                work.as_mut()
                    .copy_from(z.as_ref())
                    .map_err(|e| e.to_string())?;
                blas::trsm_lower_t_right_in_place(l, work.as_mut(), Par::Seq, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&work);
                Ok(())
            },
            || {
                work_f.copy_from(&z_f);
                solve_lower_triangular_in_place(
                    l_f.as_ref(),
                    work_f.as_mut().transpose_mut(),
                    faer::Par::Seq,
                );
                black_box(&work_f);
                Ok(())
            },
        )?;
        check_tol(
            "trsm_lower_t_right",
            "vs faer",
            rel_frob_diff_ls_vs_faer(work.as_ref(), work_f.as_ref()),
            DENSE_TOL,
        )?;
        let recon =
            blas::gemm(work.as_ref(), l.transpose(), Par::Seq).map_err(|e| e.to_string())?;
        check_tol(
            "trsm_lower_t_right",
            "residual",
            rel_frob_diff_ls(recon.as_ref(), z.as_ref()),
            DENSE_TOL,
        )?;
        table.row(
            &format!("trsm_lower_t_right N={n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );
    }

    // 3. mat_ops: mat_add_into & mat_axpy_in_place (256, 1024)
    for &(n, samples, inner) in &[(256usize, 8usize, 40usize), (1024, 6, 4)] {
        let a = gen_dense(n, n, 520 + n as u64);
        let b = gen_dense(n, n, 521 + n as u64);
        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());
        let mut out = Mat::<f64>::zeros(n, n);
        let mut out_f = faer::Mat::<f64>::zeros(n, n);

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                blas::mat_add_into(out.as_mut(), a.as_ref(), b.as_ref())
                    .map_err(|e| e.to_string())?;
                black_box(&out);
                Ok(())
            },
            || {
                faer::zip!(&mut out_f, &a_f, &b_f)
                    .for_each(|faer::unzip!(dst, x, y)| *dst = *x + *y);
                black_box(&out_f);
                Ok(())
            },
        )?;
        timing_checks::product("mat_add_into", out.as_ref(), out_f.as_ref(), false)?;
        table.row(
            &format!("mat_add_into N={n} (reuse)"),
            t_ls,
            t_f,
            Some((n * n) as f64),
        );

        let alpha = 0.375_f64;
        let mut y_ls = b.clone();
        let mut y_f = b_f.clone();
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                blas::mat_axpy_in_place(alpha, a.as_ref(), y_ls.as_mut())
                    .map_err(|e| e.to_string())?;
                black_box(&y_ls);
                Ok(())
            },
            || {
                faer::zip!(&mut y_f, &a_f).for_each(|faer::unzip!(y, x)| *y += alpha * *x);
                black_box(&y_f);
                Ok(())
            },
        )?;
        // Clean single-step check on identical fresh buffers.
        let mut chk_ls = b.clone();
        let mut chk_f = b_f.clone();
        blas::mat_axpy_in_place(alpha, a.as_ref(), chk_ls.as_mut()).map_err(|e| e.to_string())?;
        faer::zip!(&mut chk_f, &a_f).for_each(|faer::unzip!(y, x)| *y += alpha * *x);
        timing_checks::product("mat_axpy_in_place", chk_ls.as_ref(), chk_f.as_ref(), false)?;
        table.row(
            &format!("mat_axpy_in_place N={n} (reuse)"),
            t_ls,
            t_f,
            Some(2.0 * (n * n) as f64),
        );
    }

    // 4. LowRankPlusDiag (N=1024, T=16) vs materialized dense faer H * v
    {
        let n = 1024usize;
        let t = 16usize;
        let alpha = 0.25_f64;
        let b = gen_dense(t, n, 530);
        let diag: Vec<f64> = (0..n).map(|i| 1.5 + (i % 19) as f64 * 0.05).collect();
        let v = gen_col(n, 531);
        let op = LowRankPlusDiag::with_diag(alpha, b.as_ref(), &diag).map_err(|e| e.to_string())?;

        let b_f = ls_to_faer(b.as_ref());
        let mut h_f = faer::Mat::<f64>::zeros(n, n);
        faer_matmul::matmul(
            &mut h_f,
            Accum::Replace,
            b_f.transpose(),
            &b_f,
            alpha,
            faer::Par::Seq,
        );
        for (i, &d) in diag.iter().enumerate() {
            h_f[(i, i)] += d;
        }
        let v_f = col_to_faer_mat(v.as_slice());
        let mut out_ls = vec![0.0_f64; n];
        let mut out_f = faer::Mat::<f64>::zeros(n, 1);
        let mut ws =
            Workspace::with_capacity_bytes(op.workspace_bytes()).map_err(|e| e.to_string())?;

        let (t_ls, t_f) = pair(
            2,
            10,
            20,
            || {
                op.matvec_into(v.as_slice(), &mut out_ls, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&out_ls);
                Ok(())
            },
            || {
                faer_matmul::matmul(&mut out_f, Accum::Replace, &h_f, &v_f, 1.0, faer::Par::Seq);
                black_box(&out_f);
                Ok(())
            },
        )?;
        check_tol(
            "LowRankPlusDiag matvec",
            "vs dense faer",
            rel_vec_diff(&out_ls, &col_from_faer(&out_f)),
            DENSE_TOL,
        )?;
        table.row(
            "LowRankPlusDiag matvec N=1024 T=16 (reuse)",
            t_ls,
            t_f,
            Some((4 * t * n + 2 * n) as f64),
        );

        let mut q_ls = 0.0_f64;
        let mut q_f = 0.0_f64;
        let (t_ls, t_f) = pair(
            2,
            10,
            20,
            || {
                q_ls = black_box(
                    op.quad_form_with_workspace(v.as_slice(), &mut ws)
                        .map_err(|e| e.to_string())?,
                );
                Ok(())
            },
            || {
                faer_matmul::matmul(&mut out_f, Accum::Replace, &h_f, &v_f, 1.0, faer::Par::Seq);
                q_f = black_box(v_f.col(0).transpose() * out_f.col(0));
                Ok(())
            },
        )?;
        check_tol(
            "LowRankPlusDiag quad_form",
            "vs dense faer",
            rel_vec_diff(&[q_ls], &[q_f]),
            DENSE_TOL,
        )?;
        table.row(
            "LowRankPlusDiag quad_form N=1024 T=16 (reuse)",
            t_ls,
            t_f,
            Some((2 * t * n + 2 * n) as f64),
        );
    }

    // 5. compensated_dot (n=4099)
    {
        let n = 4099usize;
        let a_col = gen_col(n, 540);
        let b_col = gen_col(n, 541);
        let mut a_al = AlignedVec::<f64>::try_zeroed(n).map_err(|e| e.to_string())?;
        let mut b_al = AlignedVec::<f64>::try_zeroed(n).map_err(|e| e.to_string())?;
        a_al.copy_from_slice(a_col.as_slice());
        b_al.copy_from_slice(b_col.as_slice());
        let a_f = col_to_faer_mat(&a_al);
        let b_f = col_to_faer_mat(&b_al);

        let mut s_ls = 0.0_f64;
        let mut s_f = 0.0_f64;
        let (t_ls, t_f) = pair(
            2,
            10,
            256,
            || {
                s_ls = black_box(blas::compensated_dot(&a_al, &b_al).map_err(|e| e.to_string())?);
                Ok(())
            },
            || {
                s_f = black_box(a_f.col(0).transpose() * b_f.col(0));
                Ok(())
            },
        )?;
        let mut exact = ExactAccumulator::new();
        for (&x, &y) in a_al.iter().zip(b_al.iter()) {
            let (hi, lo) = linearspan::two_prod(x, y);
            exact.add(hi);
            exact.add(lo);
        }
        let s_exact = exact.try_finalize().map_err(|e| e.to_string())?;
        check_tol(
            "compensated_dot",
            "vs ExactAccumulator",
            rel_vec_diff(&[s_ls], &[s_exact]),
            1e-14,
        )?;
        check_tol(
            "compensated_dot",
            "vs faer dot",
            rel_vec_diff(&[s_ls], &[s_f]),
            DENSE_TOL,
        )?;
        table.row("compensated_dot n=4099", t_ls, t_f, Some((2 * n) as f64));
    }

    Ok(())
}

fn bench_dense(table: Table) -> Result<(), String> {
    // 6. EquilibratedCholesky & Cholesky::solve_refined_into (128, 512)
    for &(n, samples, inner) in &[(128usize, 8usize, 4usize), (512, 6, 1)] {
        let spd = gen_spd(n, 550 + n as u64);
        let spd_f = ls_to_faer(spd.as_ref());
        let rhs = gen_col(n, 551 + n as u64);
        let rhs_f = col_to_faer_mat(rhs.as_slice());
        let flops = (n * n * n) as f64 / 3.0;

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                let eq = EquilibratedCholesky::factor_with_par_and_policy(
                    spd.as_ref(),
                    Par::Seq,
                    CholeskyJitterPolicy::Strict,
                )
                .map_err(|e| e.to_string())?;
                black_box(&eq);
                Ok(())
            },
            || {
                let f = spd_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
                black_box(&f);
                Ok(())
            },
        )?;
        let eq = EquilibratedCholesky::factor_with_par_and_policy(
            spd.as_ref(),
            Par::Seq,
            CholeskyJitterPolicy::Strict,
        )
        .map_err(|e| e.to_string())?;
        let x_eq = eq.solve(rhs.as_ref()).map_err(|e| e.to_string())?;
        let chol_f = spd_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
        let x_f = chol_f.solve(&rhs_f);
        let x_f_vec = col_from_faer(&x_f);
        check_tol(
            "EquilibratedCholesky",
            "solution vs faer",
            rel_vec_diff(x_eq.as_slice(), &x_f_vec),
            DENSE_TOL,
        )?;
        let ax = blas::gemv(spd.as_ref(), x_eq.as_slice()).map_err(|e| e.to_string())?;
        check_tol(
            "EquilibratedCholesky",
            "residual",
            rel_vec_diff(ax.as_slice(), rhs.as_slice()),
            DENSE_TOL,
        )?;
        table.row(
            &format!("EquilibratedCholesky N={n}"),
            t_ls,
            t_f,
            Some(flops),
        );

        let chol = Cholesky::factor_with_par(spd.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let mut ws = Workspace::with_capacity_bytes(
            chol.solve_refined_workspace_bytes()
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let mut x_ref = Col::<f64>::zeros(n);
        let mut x_f_work = rhs_f.clone();
        let ref_inner = if n == 128 { 16 } else { 4 };

        let (t_ls, t_f) = pair(
            1,
            samples,
            ref_inner,
            || {
                chol.solve_refined_into(spd.as_ref(), rhs.as_ref(), x_ref.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&x_ref);
                Ok(())
            },
            || {
                x_f_work.copy_from(&rhs_f);
                chol_f.solve_in_place(&mut x_f_work);
                black_box(&x_f_work);
                Ok(())
            },
        )?;
        let ax = blas::gemv(spd.as_ref(), x_ref.as_slice()).map_err(|e| e.to_string())?;
        check_tol(
            "Cholesky solve_refined_into",
            "residual",
            rel_vec_diff(ax.as_slice(), rhs.as_slice()),
            DENSE_TOL,
        )?;
        check_tol(
            "Cholesky solve_refined_into",
            "vs faer",
            rel_vec_diff(x_ref.as_slice(), &col_from_faer(&x_f_work)),
            DENSE_TOL,
        )?;
        table.row(
            &format!("Cholesky solve_refined_into N={n} (reuse)"),
            t_ls,
            t_f,
            None,
        );
    }

    // 7. Packed Cholesky + TRSV (32, 128)
    for &(n, samples, inner) in &[(32usize, 10usize, 40usize), (128, 8, 4)] {
        let spd = gen_spd(n, 560 + n as u64);
        let spd_f = ls_to_faer(spd.as_ref());
        let rhs = gen_col(n, 561 + n as u64);
        let rhs_f = col_to_faer_mat(rhs.as_slice());

        let packed_len = packed_lower_len(n).map_err(|e| e.to_string())?;
        let mut packed_src = vec![0.0_f64; packed_len];
        for i in 0..n {
            for j in 0..=i {
                packed_src[i * (i + 1) / 2 + j] = spd[(i, j)];
            }
        }
        let mut packed_work = packed_src.clone();
        let mut x_ls = rhs.as_slice().to_vec();

        let mut work_f = spd_f.clone();
        let mut x_f = rhs_f.clone();
        let mut mem = MemBuffer::new(faer_llt::cholesky_in_place_scratch::<f64>(
            n,
            faer::Par::Seq,
            faer::Spec::default(),
        ));

        let (t_ls, t_f) = pair(
            2,
            samples,
            inner,
            || {
                packed_work.copy_from_slice(&packed_src);
                x_ls.copy_from_slice(rhs.as_slice());
                cholesky_packed_lower_in_place(n, &mut packed_work).map_err(|e| e.to_string())?;
                trsv_packed_lower_in_place(n, &packed_work, &mut x_ls)
                    .map_err(|e| e.to_string())?;
                trsv_packed_lower_t_in_place(n, &packed_work, &mut x_ls)
                    .map_err(|e| e.to_string())?;
                black_box(&x_ls);
                Ok(())
            },
            || {
                work_f.copy_from(&spd_f);
                x_f.copy_from(&rhs_f);
                faer_llt::cholesky_in_place(
                    work_f.as_mut(),
                    Default::default(),
                    faer::Par::Seq,
                    MemStack::new(&mut mem),
                    faer::Spec::default(),
                )
                .map_err(|e| format!("{e:?}"))?;
                solve_lower_triangular_in_place(work_f.as_ref(), x_f.as_mut(), faer::Par::Seq);
                solve_upper_triangular_in_place(
                    work_f.as_ref().transpose(),
                    x_f.as_mut(),
                    faer::Par::Seq,
                );
                black_box(&x_f);
                Ok(())
            },
        )?;
        let ax = blas::gemv(spd.as_ref(), &x_ls).map_err(|e| e.to_string())?;
        check_tol(
            "Packed Cholesky+TRSV",
            "residual",
            rel_vec_diff(ax.as_slice(), rhs.as_slice()),
            DENSE_TOL,
        )?;
        check_tol(
            "Packed Cholesky+TRSV",
            "vs faer",
            rel_vec_diff(&x_ls, &col_from_faer(&x_f)),
            DENSE_TOL,
        )?;
        let flops = (n * n * n) as f64 / 3.0 + 2.0 * (n * n) as f64;
        table.row(
            &format!("Packed Cholesky+TRSV N={n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );
    }

    // 8. GenSymEig (128, 256) vs faer congruence reduction
    for &(n, samples) in &[(128usize, 6usize), (256, 4)] {
        let a = gen_symmetric(n, 570 + n as u64);
        let b = gen_spd(n, 571 + n as u64);
        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());

        let faer_gen = || -> Result<(Vec<f64>, faer::Mat<f64>), String> {
            let llt_b = b_f.llt(Side::Lower).map_err(|e| format!("{e:?}"))?;
            // Standard congruence reduction M = L_B^{-1} A L_B^{-T} via two triangular
            // solves (2 n^3 FLOPs, no explicit L_B^{-1} matrix or full GEMMs).
            let mut m_f = a_f.clone();
            solve_lower_triangular_in_place(llt_b.L(), m_f.as_mut(), faer::Par::Seq);
            solve_lower_triangular_in_place(
                llt_b.L(),
                m_f.as_mut().transpose_mut(),
                faer::Par::Seq,
            );
            let eig = m_f
                .self_adjoint_eigen(Side::Lower)
                .map_err(|e| format!("{e:?}"))?;
            let ev: Vec<f64> = (0..n).map(|i| eig.S().column_vector()[i]).collect();
            let mut v = eig.U().to_owned();
            solve_upper_triangular_in_place(llt_b.L().transpose(), v.as_mut(), faer::Par::Seq);
            Ok((ev, v))
        };

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let ge = GenSymEig::factor_with_par(a.as_ref(), b.as_ref(), Par::Seq)
                    .map_err(|e| e.to_string())?;
                black_box(&ge);
                Ok(())
            },
            || {
                let ref_ge = faer_gen()?;
                black_box(&ref_ge);
                Ok(())
            },
        )?;
        let ge = GenSymEig::factor_with_par(a.as_ref(), b.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?;
        let (ev_f, _) = faer_gen()?;
        check_tol(
            "GenSymEig",
            "eigenvalues vs faer",
            rel_vec_diff(ge.eigenvalues(), &ev_f),
            DENSE_TOL,
        )?;
        let v = ge.eigenvectors();
        let av = blas::gemm(a.as_ref(), v, Par::Seq).map_err(|e| e.to_string())?;
        let bv = blas::gemm(b.as_ref(), v, Par::Seq).map_err(|e| e.to_string())?;
        let bvl = Mat::from_fn(n, n, |i, j| bv[(i, j)] * ge.eigenvalues()[j]);
        check_tol(
            "GenSymEig",
            "AV - BVL residual",
            rel_frob_diff_ls(av.as_ref(), bvl.as_ref()),
            DENSE_TOL,
        )?;
        let vtbv = blas::gemm(v.transpose(), bv.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let eye = Mat::from_fn(n, n, |i, j| f64::from(i == j));
        check_tol(
            "GenSymEig",
            "B-orthogonality",
            rel_frob_diff_ls(vtbv.as_ref(), eye.as_ref()),
            DENSE_TOL,
        )?;
        table.row(&format!("GenSymEig N={n}"), t_ls, t_f, None);
    }

    // 9. RealSchur (64, 256) vs faer eigen()
    for &(n, samples) in &[(64usize, 6usize), (256, 4)] {
        let a = gen_dense(n, n, 580 + n as u64);
        let a_f = ls_to_faer(a.as_ref());

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let s = RealSchur::factor(a.as_ref()).map_err(|e| e.to_string())?;
                black_box(&s);
                Ok(())
            },
            || {
                let e = a_f.eigen().map_err(|e| format!("{e:?}"))?;
                black_box(&e);
                Ok(())
            },
        )?;
        let schur = RealSchur::factor(a.as_ref()).map_err(|e| e.to_string())?;
        let eig_f = a_f.eigen().map_err(|e| format!("{e:?}"))?;
        let ev_f: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let c = eig_f.S().column_vector()[i];
                (c.re, c.im)
            })
            .collect();
        let scale = frobenius_norm(a.as_ref()).map_err(|e| e.to_string())?;
        check_tol(
            "RealSchur",
            "spectrum vs faer",
            match_complex_spectra(schur.eigenvalues(), &ev_f) / scale,
            DENSE_TOL,
        )?;
        check_tol(
            "RealSchur",
            "Z orthogonality",
            ortho_err(schur.z())?,
            DENSE_TOL,
        )?;
        let zt = blas::gemm(schur.z(), schur.t(), Par::Seq).map_err(|e| e.to_string())?;
        let recon =
            blas::gemm(zt.as_ref(), schur.z().transpose(), Par::Seq).map_err(|e| e.to_string())?;
        check_tol(
            "RealSchur",
            "Z T Z^T reconstruction",
            rel_frob_diff_ls(recon.as_ref(), a.as_ref()),
            DENSE_TOL,
        )?;
        table.row(&format!("RealSchur N={n}"), t_ls, t_f, None);
    }

    // 10. solve_symmetric_toeplitz_into & durbin_toeplitz_into (100, 300, 1000)
    for &(n, samples, inner) in &[(100usize, 8usize, 8usize), (300, 6, 2), (1000, 4, 1)] {
        let first_col = gen_spd_toeplitz_first_col(n + 1, 0.85);
        let rhs = gen_col(n, 590 + n as u64);
        let rhs_f = col_to_faer_mat(rhs.as_slice());
        let t_f = faer::Mat::from_fn(n, n, |i, j| first_col[i.abs_diff(j)]);
        let mut x_ls = vec![0.0_f64; n];
        let mut ws = Workspace::new();

        let (t_ls, t_other) = pair(
            1,
            samples,
            inner,
            || {
                solve_symmetric_toeplitz_into(&first_col[..n], rhs.as_slice(), &mut x_ls, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&x_ls);
                Ok(())
            },
            || {
                let sol = t_f
                    .llt(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?
                    .solve(&rhs_f);
                black_box(&sol);
                Ok(())
            },
        )?;
        let x_f = t_f
            .llt(Side::Lower)
            .map_err(|e| format!("{e:?}"))?
            .solve(&rhs_f);
        check_tol(
            "Toeplitz solve",
            "vs faer dense Cholesky",
            rel_vec_diff(&x_ls, &col_from_faer(&x_f)),
            DENSE_TOL,
        )?;
        table.row(
            &format!("Toeplitz solve N={n} (reuse)"),
            t_ls,
            t_other,
            Some((2 * n * n) as f64),
        );

        let r_tail_f = col_to_faer_mat(&first_col[1..=n]);
        let mut durbin_res = 0.0_f64;
        let (t_ls, t_other) = pair(
            1,
            samples,
            inner,
            || {
                durbin_res = black_box(
                    durbin_toeplitz_into(&first_col, &mut x_ls, None, &mut ws)
                        .map_err(|e| e.to_string())?,
                );
                black_box(&x_ls);
                Ok(())
            },
            || {
                let sol = t_f
                    .llt(Side::Lower)
                    .map_err(|e| format!("{e:?}"))?
                    .solve(&r_tail_f);
                black_box(&sol);
                Ok(())
            },
        )?;
        let x_df = t_f
            .llt(Side::Lower)
            .map_err(|e| format!("{e:?}"))?
            .solve(&r_tail_f);
        check_tol(
            "Durbin Toeplitz",
            "vs faer dense Cholesky",
            rel_vec_diff(&x_ls, &col_from_faer(&x_df)),
            DENSE_TOL,
        )?;
        if !durbin_res.is_finite() || durbin_res <= 0.0 {
            return Err("Durbin Toeplitz nonpositive Schur residual".into());
        }
        table.row(
            &format!("Durbin Toeplitz N={n} (reuse)"),
            t_ls,
            t_other,
            Some((n * n) as f64),
        );
    }

    // 11. SymEig::{nearest_psd, sqrt_psd} (64, 256)
    for &(n, samples) in &[(64usize, 6usize), (256, 4)] {
        let indef = gen_symmetric(n, 600 + n as u64);
        let indef_f = ls_to_faer(indef.as_ref());

        let faer_psd = |src: &faer::Mat<f64>, take_sqrt: bool| -> Result<faer::Mat<f64>, String> {
            let e = src
                .self_adjoint_eigen(Side::Lower)
                .map_err(|err| format!("{err:?}"))?;
            let q = e.U();
            let scaled = faer::Mat::from_fn(n, n, |i, j| {
                let w = e.S().column_vector()[j].max(0.0);
                let factor = if take_sqrt { w.sqrt() } else { w };
                q[(i, j)] * factor
            });
            let mut out = faer::Mat::<f64>::zeros(n, n);
            faer_matmul::matmul(
                &mut out,
                Accum::Replace,
                &scaled,
                q.transpose(),
                1.0,
                faer::Par::Seq,
            );
            for j in 0..n {
                for i in (j + 1)..n {
                    out[(j, i)] = out[(i, j)];
                }
            }
            Ok(out)
        };

        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let p = SymEig::nearest_psd(indef.as_ref(), 0.0).map_err(|e| e.to_string())?;
                black_box(&p);
                Ok(())
            },
            || {
                let p = faer_psd(&indef_f, false)?;
                black_box(&p);
                Ok(())
            },
        )?;
        let p_ls = SymEig::nearest_psd(indef.as_ref(), 0.0).map_err(|e| e.to_string())?;
        let p_f = faer_psd(&indef_f, false)?;
        check_bitwise_symmetric("nearest_psd", p_ls.as_ref())?;
        check_tol(
            "nearest_psd",
            "vs faer",
            rel_frob_diff_ls_vs_faer(p_ls.as_ref(), p_f.as_ref()),
            DENSE_TOL,
        )?;
        table.row(&format!("SymEig nearest_psd N={n}"), t_ls, t_f, None);

        let spd = gen_spd(n, 601 + n as u64);
        let spd_f = ls_to_faer(spd.as_ref());
        let (t_ls, t_f) = pair(
            1,
            samples,
            1,
            || {
                let s = SymEig::factor_with_par(spd.as_ref(), Par::Seq)
                    .and_then(|e| e.sqrt_psd())
                    .map_err(|e| e.to_string())?;
                black_box(&s);
                Ok(())
            },
            || {
                let s = faer_psd(&spd_f, true)?;
                black_box(&s);
                Ok(())
            },
        )?;
        let s_ls = SymEig::factor_with_par(spd.as_ref(), Par::Seq)
            .and_then(|e| e.sqrt_psd())
            .map_err(|e| e.to_string())?;
        let s_f = faer_psd(&spd_f, true)?;
        check_bitwise_symmetric("sqrt_psd", s_ls.as_ref())?;
        check_tol(
            "sqrt_psd",
            "vs faer",
            rel_frob_diff_ls_vs_faer(s_ls.as_ref(), s_f.as_ref()),
            DENSE_TOL,
        )?;
        let sq = blas::gemm(s_ls.as_ref(), s_ls.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        check_tol(
            "sqrt_psd",
            "S^2 vs A",
            rel_frob_diff_ls(sq.as_ref(), spd.as_ref()),
            DENSE_TOL,
        )?;
        table.row(&format!("SymEig sqrt_psd N={n}"), t_ls, t_f, None);
    }

    // 12. solve_discrete_sylvester (32, 64) vs faer Smith doubling
    for &(n, samples, inner) in &[(32usize, 8usize, 4usize), (64, 6, 2)] {
        let a = gen_contractive(n, 610 + n as u64);
        let b = gen_contractive(n, 611 + n as u64);
        let c = gen_dense(n, n, 612 + n as u64);
        let a_f = ls_to_faer(a.as_ref());
        let b_f = ls_to_faer(b.as_ref());
        let c_f = ls_to_faer(c.as_ref());

        let faer_sylvester = || -> faer::Mat<f64> {
            let mut a_cur = a_f.clone();
            let mut b_cur = b_f.clone();
            let mut x = c_f.clone();
            let mut tmp = faer::Mat::<f64>::zeros(n, n);
            let mut delta = faer::Mat::<f64>::zeros(n, n);
            let mut a_next = faer::Mat::<f64>::zeros(n, n);
            let mut b_next = faer::Mat::<f64>::zeros(n, n);
            for _ in 0..64 {
                faer_matmul::matmul(&mut tmp, Accum::Replace, &a_cur, &x, 1.0, faer::Par::Seq);
                faer_matmul::matmul(
                    &mut delta,
                    Accum::Replace,
                    &tmp,
                    &b_cur,
                    1.0,
                    faer::Par::Seq,
                );
                faer::zip!(&mut x, &delta).for_each(|faer::unzip!(xv, dv)| *xv += *dv);
                let x_norm = x.norm_max();
                let d_norm = delta.norm_max();
                if d_norm <= 1e-16 * x_norm.max(1.0) {
                    break;
                }
                faer_matmul::matmul(
                    &mut a_next,
                    Accum::Replace,
                    &a_cur,
                    &a_cur,
                    1.0,
                    faer::Par::Seq,
                );
                faer_matmul::matmul(
                    &mut b_next,
                    Accum::Replace,
                    &b_cur,
                    &b_cur,
                    1.0,
                    faer::Par::Seq,
                );
                std::mem::swap(&mut a_cur, &mut a_next);
                std::mem::swap(&mut b_cur, &mut b_next);
            }
            x
        };

        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref())
                    .map_err(|e| e.to_string())?;
                black_box(&x);
                Ok(())
            },
            || {
                let x = faer_sylvester();
                black_box(&x);
                Ok(())
            },
        )?;
        let x_ls = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref())
            .map_err(|e| e.to_string())?;
        let x_f = faer_sylvester();
        check_tol(
            "Discrete Sylvester",
            "vs faer",
            rel_frob_diff_ls_vs_faer(x_ls.as_ref(), x_f.as_ref()),
            DENSE_TOL,
        )?;
        let ax = blas::gemm(a.as_ref(), x_ls.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let axb = blas::gemm(ax.as_ref(), b.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let lhs = Mat::from_fn(n, n, |i, j| x_ls[(i, j)] - axb[(i, j)]);
        check_tol(
            "Discrete Sylvester",
            "residual",
            rel_frob_diff_ls(lhs.as_ref(), c.as_ref()),
            DENSE_TOL,
        )?;
        table.row(&format!("Discrete Sylvester N={n}"), t_ls, t_f, None);
    }

    // 13. Blocked *tpqrt triangular QR merge & triangular+panel update (n=64, 128)
    for &(n, samples, inner) in &[(64usize, 8usize, 8usize), (128, 6, 2)] {
        let a_top = gen_dense(2 * n, n, 630 + n as u64);
        let a_bot = gen_dense(2 * n, n, 631 + n as u64);
        let r_top = UnpivotedQr::factor_with_par(a_top.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?
            .r_factor()
            .to_owned_mat();
        let r_bot = UnpivotedQr::factor_with_par(a_bot.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?
            .r_factor()
            .to_owned_mat();
        let mut r_out = Mat::<f64>::zeros(n, n);
        let mut ws = Workspace::with_capacity_bytes(
            triangular_qr_merge_workspace_bytes(n).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        let stacked_f = faer::Mat::from_fn(2 * n, n, |i, j| {
            if i < n {
                r_top[(i, j)]
            } else {
                r_bot[(i - n, j)]
            }
        });
        let bs_f = faer_qr::recommended_block_size::<f64>(2 * n, n);
        let mut qr_f = stacked_f.clone();
        let mut coeff_f = faer::Mat::<f64>::zeros(bs_f, n);
        let mut mem_f = MemBuffer::new(faer_qr::qr_in_place_scratch::<f64>(
            2 * n,
            n,
            bs_f,
            faer::Par::Seq,
            faer::Spec::default(),
        ));
        let flops = (2.0 / 3.0) * (n * n * n) as f64;
        let (t_ls, t_f) = pair(
            1,
            samples,
            inner,
            || {
                merge_triangular_qr_into(r_top.as_ref(), r_bot.as_ref(), r_out.as_mut(), &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&r_out);
                Ok(())
            },
            || {
                qr_f.copy_from(&stacked_f);
                faer_qr::qr_in_place(
                    qr_f.as_mut(),
                    coeff_f.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut mem_f),
                    faer::Spec::default(),
                );
                black_box(&qr_f);
                Ok(())
            },
        )?;
        let gram_ls = blas::gemm(r_out.as_ref().transpose(), r_out.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?;
        let gram_f = stacked_f.transpose() * &stacked_f;
        check_tol(
            "merge_triangular_qr_into",
            "Gram vs faer",
            rel_frob_diff_ls_vs_faer(gram_ls.as_ref(), gram_f.as_ref()),
            DENSE_TOL,
        )?;
        table.row(
            &format!("merge_triangular_qr N={n} (reuse)"),
            t_ls,
            t_f,
            Some(flops),
        );
    }

    // 14. update_triangular_qr_panel_in_place (512x64), ColPivQr WY Q^T (2048x32x8), & TSQR 100kx32
    {
        let (m, n) = (512usize, 64usize);
        let a_init = gen_dense(2 * n, n, 640);
        let panel = gen_dense(m, n, 641);
        let r_init = UnpivotedQr::factor_with_par(a_init.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?
            .r_factor()
            .to_owned_mat();
        let mut r_work = r_init.clone();
        let mut ws = Workspace::with_capacity_bytes(
            triangular_qr_panel_workspace_bytes(m, n).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let stacked_f = faer::Mat::from_fn(n + m, n, |i, j| {
            if i < n {
                r_init[(i, j)]
            } else {
                panel[(i - n, j)]
            }
        });
        let bs_f = faer_qr::recommended_block_size::<f64>(n + m, n);
        let mut qr_f = stacked_f.clone();
        let mut coeff_f = faer::Mat::<f64>::zeros(bs_f, n);
        let mut mem_f = MemBuffer::new(faer_qr::qr_in_place_scratch::<f64>(
            n + m,
            n,
            bs_f,
            faer::Par::Seq,
            faer::Spec::default(),
        ));
        let (t_ls, t_f) = pair(
            1,
            6,
            2,
            || {
                r_work
                    .as_mut()
                    .copy_from(r_init.as_ref())
                    .map_err(|e| e.to_string())?;
                update_triangular_qr_panel_in_place(r_work.as_mut(), panel.as_ref(), &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&r_work);
                Ok(())
            },
            || {
                qr_f.copy_from(&stacked_f);
                faer_qr::qr_in_place(
                    qr_f.as_mut(),
                    coeff_f.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut mem_f),
                    faer::Spec::default(),
                );
                black_box(&qr_f);
                Ok(())
            },
        )?;
        let gram_ls = blas::gemm(r_work.as_ref().transpose(), r_work.as_ref(), Par::Seq)
            .map_err(|e| e.to_string())?;
        let gram_f = stacked_f.transpose() * &stacked_f;
        check_tol(
            "update_triangular_qr_panel_in_place",
            "Gram vs faer",
            rel_frob_diff_ls_vs_faer(gram_ls.as_ref(), gram_f.as_ref()),
            DENSE_TOL,
        )?;
        table.row(
            "update_triangular_qr_panel 512x64 (reuse)",
            t_ls,
            t_f,
            Some(2.0 * (m * n * n) as f64),
        );

        let (qm, qp, nrhs) = (2048usize, 32usize, 8usize);
        let qa = gen_dense(qm, qp, 642);
        let qrhs = gen_dense(qm, nrhs, 643);
        let cpqr = ColPivQr::factor_with_par(qa.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let _ = cpqr.q_cols(0..1).map_err(|e| e.to_string())?;
        let mut qws = Workspace::with_capacity_bytes(
            cpqr.q_cols_workspace_bytes(nrhs)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let mut qt_out = Mat::<f64>::zeros(qm, nrhs);
        let cpqr_f = ls_to_faer(qa.as_ref()).col_piv_qr();
        let qrhs_f = ls_to_faer(qrhs.as_ref());
        let mut qt_f = qrhs_f.clone();
        let mut qmem_f = MemBuffer::new(
            apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
                qm,
                cpqr_f.Q_coeff().nrows(),
                nrhs,
            ),
        );
        let (t_ls, t_f) = pair(
            1,
            8,
            4,
            || {
                cpqr.apply_q_transpose_left_into(qrhs.as_ref(), qt_out.as_mut(), &mut qws)
                    .map_err(|e| e.to_string())?;
                black_box(&qt_out);
                Ok(())
            },
            || {
                qt_f.copy_from(&qrhs_f);
                apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
                    cpqr_f.Q_basis(),
                    cpqr_f.Q_coeff(),
                    faer::Conj::No,
                    qt_f.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut qmem_f),
                );
                black_box(&qt_f);
                Ok(())
            },
        )?;
        let mut roundtrip = Mat::<f64>::zeros(qm, nrhs);
        cpqr.apply_q_left_into(qt_out.as_ref(), roundtrip.as_mut(), &mut qws)
            .map_err(|e| e.to_string())?;
        check_tol(
            "ColPivQr apply_q_transpose_left_into",
            "roundtrip",
            rel_frob_diff_ls(roundtrip.as_ref(), qrhs.as_ref()),
            DENSE_TOL,
        )?;
        table.row(
            "ColPivQr apply_qt_left 2048x32x8 (reuse)",
            t_ls,
            t_f,
            Some(4.0 * (qm * qp * nrhs) as f64),
        );

        let (tm, tp) = (100_000usize, 32usize);
        let ta = gen_dense(tm, tp, 644);
        let ta_f = ls_to_faer(ta.as_ref());
        let tsqr_flops = 2.0 * (tm * tp * tp) as f64 - (2.0 / 3.0) * (tp * tp * tp) as f64;
        let mut r_1t: Option<Mat<f64>> = None;
        for &(par_ls, par_f, tag) in &[
            (Par::Seq, faer::Par::Seq, "1T"),
            (Par::Threads(4), faer::Par::rayon(4), "4T"),
        ] {
            faer::set_global_parallelism(par_f);
            let (t_ls, t_f) = pair(
                1,
                6,
                1,
                || {
                    let qr = UnpivotedQr::factor_with_par(ta.as_ref(), par_ls)
                        .map_err(|e| e.to_string())?;
                    black_box(&qr);
                    Ok(())
                },
                || {
                    let qr = ta_f.qr();
                    black_box(&qr);
                    Ok(())
                },
            )?;
            let qr_chk =
                UnpivotedQr::factor_with_par(ta.as_ref(), par_ls).map_err(|e| e.to_string())?;
            if let Some(ref ref_r) = r_1t {
                for j in 0..tp {
                    for i in 0..tp {
                        if qr_chk.r_factor()[(i, j)].to_bits() != ref_r[(i, j)].to_bits() {
                            return Err(format!("TSQR 100kx32 0-ULP mismatch at ({i}, {j})"));
                        }
                    }
                }
            } else {
                let gram_r = blas::gemm(qr_chk.r_factor().transpose(), qr_chk.r_factor(), Par::Seq)
                    .map_err(|e| e.to_string())?;
                let gram_f = ta_f.transpose() * &ta_f;
                check_tol(
                    "UnpivotedQr 100kx32",
                    "Gram vs faer",
                    rel_frob_diff_ls_vs_faer(gram_r.as_ref(), gram_f.as_ref()),
                    DENSE_TOL,
                )?;
                r_1t = Some(qr_chk.r_factor().to_owned_mat());
            }
            table.row(
                &format!("UnpivotedQr 100kx32 ({tag})"),
                t_ls,
                t_f,
                Some(tsqr_flops),
            );
        }
        faer::set_global_parallelism(faer::Par::Seq);
    }

    Ok(())
}

fn bench_sparse(table: Table) -> Result<(), String> {
    // 13. spmv_csr_into & spmm_csr_into (K=16) on 2D Grid 50x50 & 100x100
    for &(side, samples, inner_mv, inner_mm) in
        &[(50usize, 10usize, 100usize, 20usize), (100, 8, 25, 4)]
    {
        let (csr, csc_f) = build_grid_laplacian_2d_csr(side, 0.01)?;
        let n = csr.nrows();
        let x = gen_col(n, 620 + side as u64);
        let x_f = col_to_faer_mat(x.as_slice());
        let mut y_ls = vec![0.0_f64; n];
        let mut y_f = faer::Mat::<f64>::zeros(n, 1);

        let (t_ls, t_f) = pair(
            2,
            samples,
            inner_mv,
            || {
                spmv_csr_into(csr.as_view(), x.as_slice(), &mut y_ls).map_err(|e| e.to_string())?;
                black_box(&y_ls);
                Ok(())
            },
            || {
                sparse_dense_matmul(
                    y_f.as_mut(),
                    Accum::Replace,
                    csc_f.as_ref(),
                    x_f.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&y_f);
                Ok(())
            },
        )?;
        check_tol(
            "spmv_csr",
            "vs faer",
            rel_vec_diff(&y_ls, &col_from_faer(&y_f)),
            DENSE_TOL,
        )?;
        table.row(
            &format!("2D Grid {side}x{side} spmv_csr (reuse)"),
            t_ls,
            t_f,
            Some((2 * csr.nnz()) as f64),
        );

        let k_cols = 16usize;
        let b_mat = gen_dense(n, k_cols, 621 + side as u64);
        let mut b_rm = vec![0.0_f64; n * k_cols];
        for i in 0..n {
            for j in 0..k_cols {
                b_rm[i * k_cols + j] = b_mat[(i, j)];
            }
        }
        let b_f = ls_to_faer(b_mat.as_ref());
        let mut out_rm = vec![0.0_f64; n * k_cols];
        let mut out_f = faer::Mat::<f64>::zeros(n, k_cols);

        let (t_ls, t_f) = pair(
            2,
            samples,
            inner_mm,
            || {
                spmm_csr_into(csr.as_view(), &b_rm, k_cols, &mut out_rm)
                    .map_err(|e| e.to_string())?;
                black_box(&out_rm);
                Ok(())
            },
            || {
                sparse_dense_matmul(
                    out_f.as_mut(),
                    Accum::Replace,
                    csc_f.as_ref(),
                    b_f.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
                black_box(&out_f);
                Ok(())
            },
        )?;
        let out_view =
            MatRef::from_row_major_slice(&out_rm, n, k_cols).map_err(|e| e.to_string())?;
        check_tol(
            "spmm_csr",
            "vs faer",
            rel_frob_diff_ls_vs_faer(out_view, out_f.as_ref()),
            DENSE_TOL,
        )?;
        table.row(
            &format!("2D Grid {side}x{side} spmm_csr K=16 (reuse)"),
            t_ls,
            t_f,
            Some((2 * csr.nnz() * k_cols) as f64),
        );
    }

    // 14. Matrix-free solve_spd_cg_op_into on 2D Grid 50x50
    {
        let side = 50usize;
        let (csc, _) = build_grid_laplacian_2d(side, 0.01)?;
        let (csr, _) = build_grid_laplacian_2d_csr(side, 0.01)?;
        let n = csr.nrows();
        let rhs = gen_col(n, 950);
        let b = rhs.as_slice();
        let inv_diag: Vec<f64> = (0..n).map(|i| csr.get_or_zero(i, i).recip()).collect();

        let mut x_ls = vec![0.0_f64; n];
        let mut y_ref = vec![0.0_f64; n];
        let mut ws = Workspace::new();
        let mut pcg = grid::Pcg::new(n);

        let (t_ls, t_other) = pair(
            1,
            8,
            1,
            || {
                x_ls.fill(0.0);
                let iters = solve_spd_cg_op_into(
                    n,
                    |v, out| spmv_csr_into(csr.as_view(), v, out),
                    |r, z| {
                        for ((dst, &ri), &di) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                            *dst = di * ri;
                        }
                        Ok(())
                    },
                    b,
                    &mut x_ls,
                    PCG_TOL,
                    2_000,
                    &mut ws,
                )
                .map_err(|e| e.to_string())?;
                black_box((iters, &x_ls));
                Ok(())
            },
            || {
                y_ref.fill(0.0);
                let iters = pcg.solve(csc.as_view(), b, &mut y_ref, PCG_TOL, 2_000)?;
                black_box((iters, &y_ref));
                Ok(())
            },
        )?;
        grid::check_residual(csc.as_view(), b, &x_ls, PCG_TOL)?;
        grid::check_residual(csc.as_view(), b, &y_ref, PCG_TOL)?;
        table.comparison(
            "2D Grid 50x50 matrix-free PCG",
            t_ls,
            t_other,
            None,
            Baseline::GridPcg,
        );
    }

    Ok(())
}

pub(crate) fn run(table: Table) -> Result<(), String> {
    table.header("Regime 5: Extended v0.1.4 BLAS, dense and sparse APIs (Seq)");
    faer::set_global_parallelism(faer::Par::Seq);
    bench_blas(table)?;
    bench_dense(table)?;
    bench_sparse(table)
}
