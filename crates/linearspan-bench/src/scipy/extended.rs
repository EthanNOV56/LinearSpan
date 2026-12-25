//! Extended v0.1.4 / Wave 2 / Wave 3 differential fixtures for `--scipy`.

use linearspan::{
    BandedCholesky, Col, ColPivQr, CscMat, EquilibratedLu, GivensQrState, Mat, Par, SparseCholesky,
    SymEig, SymbolicSparseCholesky, ThinSvd, UnpivotedQr, Workspace, blas,
    merge_triangular_qr_into, sparse_spd_trace_ainv_b_with_workspace,
    update_triangular_qr_panel_in_place,
};

use crate::data::{build_hp_filter_bands, gen_col, gen_dense, gen_invertible, gen_symmetric};

use super::Fixtures;

impl Fixtures {
    pub(super) fn extended_scipy(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut ws = Workspace::new();

        // 1. EquilibratedLu on a strongly row/col graded invertible matrix.
        {
            let n = 20_usize;
            let raw = gen_invertible(n, 1901);
            let rs: Vec<f64> = (0..n)
                .map(|i| 2.0_f64.powi(((i % 10) as i32 - 5) * 10))
                .collect();
            let cs: Vec<f64> = (0..n)
                .map(|j| 2.0_f64.powi(((j % 10) as i32 - 5) * 10))
                .collect();
            let a = Mat::from_fn(n, n, |i, j| raw[(i, j)] * rs[i] * cs[j]);
            let x_unit = gen_col(n, 1902);
            let raw_b = blas::gemv(raw.as_ref(), x_unit.as_slice())?;
            let b = Col::from_fn(n, |i| raw_b[i] * rs[i]);
            let lu = EquilibratedLu::factor(a.as_ref())?;
            let x = lu.solve(b.as_ref())?;
            let inv = lu.inverse()?;
            let (sgn, ld) = lu.log_abs_det();
            self.matrix(a.as_ref());
            self.vector(&rs);
            self.vector(&cs);
            self.vector(x_unit.as_slice());
            self.vector(b.as_slice());
            self.vector(x.as_slice());
            self.matrix(inv.as_ref());
            self.vector(&[sgn, ld]);
        }

        // 2. GivensQrState streaming & merge least squares.
        {
            let (m, p) = (40_usize, 8_usize);
            let x = gen_dense(m, p, 1911);
            let y = gen_col(m, 1912);
            let mut s1 = GivensQrState::new(p)?;
            let mut s2 = GivensQrState::new(p)?;
            let mut row = vec![0.0; p];
            for i in 0..m / 2 {
                for j in 0..p {
                    row[j] = x[(i, j)];
                }
                s1.push_row(&row, y[i])?;
            }
            for i in m / 2..m {
                for j in 0..p {
                    row[j] = x[(i, j)];
                }
                s2.push_row(&row, y[i])?;
            }
            s1.merge_in_place(&s2)?;
            let beta = s1.solve_ls(1e-12)?;
            self.matrix(x.as_ref());
            self.vector(y.as_slice());
            self.vector(beta.as_slice());
        }

        // 3. SymEig::{inv_sqrt_psd, psd_pinv_with_rank} on rank-deficient PSD.
        {
            let n = 16_usize;
            let raw = gen_dense(n, 12, 1921);
            let psd = blas::gemm(raw.as_ref(), raw.as_ref().transpose(), Par::Seq)?;
            let eig = SymEig::factor(psd.as_ref())?;
            let inv_sqrt = eig.inv_sqrt_psd(Some(1e-10))?;
            let (pinv, rank) = eig.psd_pinv_with_rank(Some(1e-10))?;
            self.matrix(psd.as_ref());
            self.matrix(inv_sqrt.as_ref());
            self.matrix(pinv.as_ref());
            self.vector(&[rank as f64]);
        }

        // 4. BandedCholesky::solve_refined_into on stiff HP filter (lambda=14400).
        {
            let n = 80_usize;
            let (d0, d1, d2) = build_hp_filter_bands(n, 14_400.0);
            let bands: [&[f64]; 3] = [&d0, &d1, &d2];
            let rhs = gen_col(n, 1931);
            let chol = BandedCholesky::factor(&bands)?;
            let mut x_ref = vec![0.0; n];
            chol.solve_refined_into(&bands, rhs.as_slice(), &mut x_ref, &mut ws)?;
            self.vector(&d0);
            self.vector(&d1);
            self.vector(&d2);
            self.vector(rhs.as_slice());
            self.vector(&x_ref);
            self.vector(&[chol.log_det()]);
        }

        // 5. 3-phase SparseCholesky, blocked multi-RHS solve_mat_into, and Takahashi SelInv
        //    on a composite 36x36 graph (5x5 2D grid + 8-node arrowhead + 3-node disconnected block).
        {
            let n = 36_usize;
            let build_composite =
                |diag_shift: f64, edge_scale: f64| -> Result<CscMat, linearspan::Error> {
                    let mut t = Vec::new();
                    // Component 1: 5x5 2D grid (0..25)
                    for y in 0..5_usize {
                        for x in 0..5_usize {
                            let u = y * 5 + x;
                            t.push((u, u, 4.3 + diag_shift + 0.02 * (u as f64)));
                            if x + 1 < 5 {
                                t.push((u + 1, u, -0.95 * edge_scale));
                                t.push((u, u + 1, -0.95 * edge_scale));
                            }
                            if y + 1 < 5 {
                                t.push((u + 5, u, -0.9 * edge_scale));
                                t.push((u, u + 5, -0.9 * edge_scale));
                            }
                        }
                    }
                    // Component 2: 8-node arrowhead (hub at 25, leaves 26..33)
                    t.push((25, 25, 12.0 + diag_shift));
                    for leaf in 26..33_usize {
                        let w = -0.45 * edge_scale * (1.0 + 0.05 * ((leaf - 26) as f64));
                        t.push((leaf, leaf, 3.2 + diag_shift + 0.03 * (leaf as f64)));
                        t.push((leaf, 25, w));
                        t.push((25, leaf, w));
                    }
                    // Component 3: Disconnected 3x3 dense SPD block (33..36)
                    for j in 33..36_usize {
                        t.push((j, j, 5.0 + diag_shift));
                        for i in (j + 1)..36_usize {
                            t.push((i, j, 0.6 * edge_scale));
                            t.push((j, i, 0.6 * edge_scale));
                        }
                    }
                    CscMat::from_triplets(n, n, &t)
                };

            let a_init = build_composite(0.0, 1.0)?;
            let a_refac = build_composite(0.25, 0.92)?;
            let sym = SymbolicSparseCholesky::analyze(a_init.as_view())?;
            let mut chol = SparseCholesky::factor_with_symbolic(&sym, a_init.as_view(), &mut ws)?;
            chol.refactor_into(a_refac.as_view(), &mut ws)?;

            let k_rhs = 11_usize;
            let rhs = gen_dense(n, k_rhs, 1941);
            let sol_mat = chol.solve_mat(rhs.as_ref())?;
            let mut sol_mat_in = Mat::zeros(n, k_rhs);
            chol.solve_mat_into(rhs.as_ref(), sol_mat_in.as_mut(), &mut ws)?;

            let mut sel = chol.selected_inverse()?;
            chol.selected_inverse_into(&mut sel, &mut ws)?;
            let inv_diag = chol.inverse_diag()?;

            let mut b_triplets = Vec::new();
            let mut mask = Mat::zeros(n, n);
            for col in 0..n {
                if let Some((rows, _)) = sel.col_entries(col) {
                    for &row in rows {
                        mask[(row, col)] = 1.0;
                        if row >= col {
                            let val = ((row * 7 + col * 13 + 5) as f64 * 0.29).sin();
                            b_triplets.push((row, col, val));
                            if row != col {
                                b_triplets.push((col, row, val));
                            }
                        }
                    }
                }
            }
            let b_csc = CscMat::from_triplets(n, n, &b_triplets)?;
            let tr_ab = sparse_spd_trace_ainv_b_with_workspace(&chol, b_csc.as_view(), &mut ws)?;

            let a_dense_vec = a_refac.to_dense_row_major()?;
            let a_dense = Mat::from_fn(n, n, |i, j| a_dense_vec[i * n + j]);
            let sel_csc = sel.into_csc()?;
            let sel_dense_vec = sel_csc.to_dense_row_major()?;
            let sel_dense = Mat::from_fn(n, n, |i, j| sel_dense_vec[i * n + j]);
            let b_dense_vec = b_csc.to_dense_row_major()?;
            let b_dense = Mat::from_fn(n, n, |i, j| b_dense_vec[i * n + j]);

            self.matrix(a_dense.as_ref());
            self.matrix(rhs.as_ref());
            self.matrix(sol_mat.as_ref());
            self.matrix(sol_mat_in.as_ref());
            self.matrix(sel_dense.as_ref());
            self.matrix(mask.as_ref());
            self.vector(&inv_diag);
            self.matrix(b_dense.as_ref());
            self.vector(&[chol.log_det(), tr_ab]);
        }

        // 6. Fixed-tree TSQR UnpivotedQr (m = 2100 >> n = 20, full-rank & rank-deficient) with
        //    0-ULP 1T == 2T == 4T determinism check.
        for (idx, rank_def) in [false, true].into_iter().enumerate() {
            let (m, n) = (2_100_usize, 20_usize);
            let mut a = gen_dense(m, n, 1951 + idx as u64);
            if rank_def {
                for i in 0..m {
                    a[(i, 7)] = 0.0;
                    a[(i, 18)] = 1.5 * a[(i, 2)] - 0.5 * a[(i, 5)];
                }
            }
            let rhs = gen_dense(m, 4, 1961 + idx as u64);
            let qr_seq = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq)?;
            let qr_2t = UnpivotedQr::factor_with_par(a.as_ref(), Par::Threads(2))?;
            let qr_4t = UnpivotedQr::factor_with_par(a.as_ref(), Par::Threads(4))?;
            if !crate::oracles::check_bitwise_eq_mat(qr_seq.r_factor(), qr_2t.r_factor())
                || !crate::oracles::check_bitwise_eq_mat(qr_seq.r_factor(), qr_4t.r_factor())
            {
                return Err("TSQR UnpivotedQr R changed across thread budgets".into());
            }
            let q_thin = qr_seq.q_cols(0..n)?;
            let q_thin_4t = qr_4t.q_cols(0..n)?;
            if !crate::oracles::check_bitwise_eq_mat(q_thin.as_ref(), q_thin_4t.as_ref()) {
                return Err("TSQR UnpivotedQr q_cols changed across thread budgets".into());
            }
            let q_null = qr_seq.q_cols(n..n + 6)?;
            let mut q_rhs = rhs.clone();
            qr_seq.apply_q_left_in_place(q_rhs.as_mut(), &mut ws)?;
            let mut qt_a = a.clone();
            qr_seq.apply_q_transpose_left_in_place(qt_a.as_mut(), &mut ws)?;
            let mut roundtrip = rhs.clone();
            qr_seq.apply_q_left_in_place(roundtrip.as_mut(), &mut ws)?;
            qr_seq.apply_q_transpose_left_in_place(roundtrip.as_mut(), &mut ws)?;

            self.matrix(a.as_ref());
            self.matrix(rhs.as_ref());
            self.matrix(qr_seq.r_factor());
            self.matrix(q_thin.as_ref());
            self.matrix(q_null.as_ref());
            self.matrix(qt_a.as_ref().subrows(0, n)?);
            self.matrix(roundtrip.as_ref());
        }

        // 7. Blocked *tpqrt triangular QR merge & panel update (multi-block n = 40 > TPQRT_NB = 32).
        {
            let (m_chunk, n) = (56_usize, 40_usize);
            let a_full = gen_dense(3 * m_chunk, n, 1971);
            let c0 = a_full.as_ref().subrows(0, m_chunk)?;
            let c1 = a_full.as_ref().subrows(m_chunk, m_chunk)?;
            let c2 = a_full.as_ref().subrows(2 * m_chunk, m_chunk)?;

            let r0 = UnpivotedQr::factor(c0)?.r_factor().to_owned_mat();
            let r1 = UnpivotedQr::factor(c1)?.r_factor().to_owned_mat();
            let r2 = UnpivotedQr::factor(c2)?.r_factor().to_owned_mat();

            let mut r01 = Mat::zeros(n, n);
            merge_triangular_qr_into(r0.as_ref(), r1.as_ref(), r01.as_mut(), &mut ws)?;
            let mut r_tree = Mat::zeros(n, n);
            merge_triangular_qr_into(r01.as_ref(), r2.as_ref(), r_tree.as_mut(), &mut ws)?;

            let mut r_stream = r0.clone();
            update_triangular_qr_panel_in_place(r_stream.as_mut(), c1, &mut ws)?;
            update_triangular_qr_panel_in_place(r_stream.as_mut(), c2, &mut ws)?;

            self.matrix(a_full.as_ref());
            self.matrix(r_tree.as_ref());
            self.matrix(r_stream.as_ref());
        }

        // 8. ColPivQr compact-WY Q actions across tall full-rank, rank-deficient, wide, and equilibrated.
        for (idx, (m, p, rank_def, wide_eq)) in [
            (56_usize, 20_usize, false, false),
            (48, 16, true, false),
            (18, 30, false, false),
            (52, 14, false, true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut a = gen_dense(m, p, 1981 + idx as u64);
            if rank_def {
                for i in 0..m {
                    a[(i, 12)] = 2.0 * a[(i, 0)] - a[(i, 1)];
                    a[(i, 13)] = 0.0;
                    a[(i, 14)] = -0.5 * a[(i, 3)] + a[(i, 4)];
                }
            } else if wide_eq {
                for j in 0..p {
                    let scale = 2.0_f64.powi((j as i32 - 7) * 18);
                    for i in 0..m {
                        a[(i, j)] *= scale;
                    }
                }
            }
            let rhs = gen_dense(m, 5, 1991 + idx as u64);
            let qr = if wide_eq {
                ColPivQr::factor_equilibrated(a.as_ref())?
            } else {
                ColPivQr::factor(a.as_ref())?
            };
            let q_full = qr.q_cols(0..m)?;
            let mut q_rhs = Mat::zeros(m, 5);
            qr.apply_q_left_into(rhs.as_ref(), q_rhs.as_mut(), &mut ws)?;
            let mut qt_rhs = Mat::zeros(m, 5);
            qr.apply_q_transpose_left_into(rhs.as_ref(), qt_rhs.as_mut(), &mut ws)?;

            let perm_f64: Vec<f64> = qr.pivot_order().iter().map(|&c| c as f64).collect();
            let scales_f64: Vec<f64> = qr
                .col_scale_exponents()
                .iter()
                .map(|&e| 2.0_f64.powi(e))
                .collect();

            self.matrix(a.as_ref());
            self.matrix(rhs.as_ref());
            self.vector(&perm_f64);
            self.vector(&scales_f64);
            self.matrix(qr.r_factor());
            self.matrix(q_full.as_ref());
            self.matrix(q_rhs.as_ref());
            self.matrix(qt_rhs.as_ref());
        }

        // 9. Blocked triangular-output GEMMT (lower & upper, Workspace & WorkspaceFrame, 1T == 2T == 4T)
        //    with strict unread-triangle NaN sentinel isolation across non-power-of-two blocks.
        {
            let (n, k) = (75_usize, 53_usize);
            let a = gen_dense(n, k, 2001);
            let b = gen_dense(k, n, 2002);
            let c0 = gen_dense(n, n, 2003);
            let (alpha, beta) = (1.25_f64, -0.5_f64);
            let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x3333);

            let mut c_lo = c0.clone();
            let mut c_up = c0.to_row_major();
            for j in 0..n {
                for i in 0..j {
                    c_lo[(i, j)] = sentinel;
                }
                for i in (j + 1)..n {
                    c_up[(i, j)] = sentinel;
                }
            }
            let mut c_lo_fr = c_lo.clone();
            let mut c_up_fr = c_up.clone();

            blas::gemmt_lower_into(
                beta,
                c_lo.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )?;
            blas::gemmt_upper_into(
                beta,
                c_up.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )?;

            let fbytes = blas::gemmt_workspace_bytes(n, k, Par::Threads(4))?;
            let mut fws = Workspace::with_capacity_bytes(fbytes)?;
            blas::gemmt_lower_into_with_frame(
                beta,
                c_lo_fr.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                fws.scope(),
            )?;
            blas::gemmt_upper_into_with_frame(
                beta,
                c_up_fr.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                fws.scope(),
            )?;

            for j in 0..n {
                for i in 0..n {
                    if i >= j {
                        if c_lo[(i, j)].to_bits() != c_lo_fr[(i, j)].to_bits() {
                            return Err("gemmt_lower 1T vs 4T bitwise mismatch".into());
                        }
                    } else if c_lo[(i, j)].to_bits() != sentinel.to_bits()
                        || c_lo_fr[(i, j)].to_bits() != sentinel.to_bits()
                    {
                        return Err("gemmt_lower touched strict upper triangle".into());
                    } else {
                        c_lo[(i, j)] = 0.0;
                    }

                    if i <= j {
                        if c_up[(i, j)].to_bits() != c_up_fr[(i, j)].to_bits() {
                            return Err("gemmt_upper 1T vs 4T bitwise mismatch".into());
                        }
                    } else if c_up[(i, j)].to_bits() != sentinel.to_bits()
                        || c_up_fr[(i, j)].to_bits() != sentinel.to_bits()
                    {
                        return Err("gemmt_upper touched strict lower triangle".into());
                    } else {
                        c_up[(i, j)] = 0.0;
                    }
                }
            }

            self.vector(&[alpha, beta]);
            self.matrix(a.as_ref());
            self.matrix(b.as_ref());
            self.matrix(c0.as_ref());
            self.matrix(c_lo.as_ref());
            self.matrix(c_up.as_ref());
        }

        // 10. Values-only SymEig (1-stage N=64, 2-stage SBR N=520 with 1T==4T bitwise check,
        //     and extreme dyadic scales 2^-900 / 2^900) vs scipy.linalg.eigvalsh.
        for &(n, seed) in &[(64_usize, 2011_u64), (520, 2012)] {
            let a = gen_symmetric(n, seed);
            let ev_seq = SymEig::eigenvalues_only_with_par(a.as_ref(), Par::Seq)?;
            let mut ev_par = vec![0.0_f64; n];
            let mut ev_ws = Workspace::with_capacity_bytes(
                SymEig::eigenvalues_only_workspace_bytes(n, Par::Threads(4))?,
            )?;
            SymEig::eigenvalues_only_into_with_par(
                a.as_ref(),
                &mut ev_par,
                Par::Threads(4),
                &mut ev_ws,
            )?;
            if !crate::oracles::check_bitwise_eq_slice(&ev_seq, &ev_par) {
                return Err(format!("SymEig::eigenvalues_only N={n} 1T vs 4T mismatch").into());
            }
            self.matrix(a.as_ref());
            self.vector(&ev_seq);
        }
        {
            let a_base = gen_symmetric(24, 2013);
            let a_lo = Mat::from_fn(24, 24, |i, j| a_base[(i, j)] * 2.0_f64.powi(-900));
            let a_hi = Mat::from_fn(24, 24, |i, j| a_base[(i, j)] * 2.0_f64.powi(900));
            let ev_lo = SymEig::eigenvalues_only(a_lo.as_ref())?;
            let ev_hi = SymEig::eigenvalues_only(a_hi.as_ref())?;
            self.matrix(a_base.as_ref());
            self.vector(&ev_lo);
            self.vector(&ev_hi);
        }

        // 11. Values-only ThinSvd (1-stage 64x48, 2-stage SBR 260x260, tall QR+SBR 420x260
        //     with 1T==4T bitwise checks, and extreme scales 2^-900 / 2^900) vs scipy.linalg.svd.
        for &(m, n, seed) in &[
            (64_usize, 48_usize, 2021_u64),
            (260, 260, 2022),
            (420, 260, 2023),
        ] {
            let a = gen_dense(m, n, seed);
            let sv_seq = ThinSvd::singular_values_only_with_par(a.as_ref(), Par::Seq)?;
            let mut sv_par = vec![0.0_f64; m.min(n)];
            let mut sv_ws = Workspace::with_capacity_bytes(
                ThinSvd::singular_values_only_workspace_bytes(m, n, Par::Threads(4))?,
            )?;
            ThinSvd::singular_values_only_into_with_par(
                a.as_ref(),
                &mut sv_par,
                Par::Threads(4),
                &mut sv_ws,
            )?;
            if !crate::oracles::check_bitwise_eq_slice(&sv_seq, &sv_par) {
                return Err(
                    format!("ThinSvd::singular_values_only {m}x{n} 1T vs 4T mismatch").into(),
                );
            }
            self.matrix(a.as_ref());
            self.vector(&sv_seq);
        }
        {
            let a_base = gen_dense(24, 20, 2024);
            let a_lo = Mat::from_fn(24, 20, |i, j| a_base[(i, j)] * 2.0_f64.powi(-900));
            let a_hi = Mat::from_fn(24, 20, |i, j| a_base[(i, j)] * 2.0_f64.powi(900));
            let sv_lo = ThinSvd::singular_values_only(a_lo.as_ref())?;
            let sv_hi = ThinSvd::singular_values_only(a_hi.as_ref())?;
            self.matrix(a_base.as_ref());
            self.vector(&sv_lo);
            self.vector(&sv_hi);
        }

        Ok(())
    }
}
