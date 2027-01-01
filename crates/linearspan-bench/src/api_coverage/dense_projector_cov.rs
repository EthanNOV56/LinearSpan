//! Oracle and paired benchmark coverage for Issue #62 `WeightedOrthogonalProjector` incremental
//! 1-column append and `CertifiedMgs2Projector` (`Mgs2ColStatus`) strict non-FMA MGS2.

#![forbid(unsafe_code)]

use std::hint::black_box;

use linearspan::{
    CertifiedMgs2Projector, IndicatorSubspace, Mat, Mgs2ColStatus, WeightedOrthogonalProjector,
    Workspace,
};

use crate::bench::Baseline;
use crate::data::{gen_col, gen_dense, ls_to_faer};
use crate::timing::pair;

use super::{CovRunner, DENSE_TOL, check_tol};

fn mat_cols(a: &Mat<f64>) -> Vec<Vec<f64>> {
    (0..a.ncols())
        .map(|j| (0..a.nrows()).map(|i| a[(i, j)]).collect())
        .collect()
}

fn faer_weighted_project(cols: &[Vec<f64>], weights: Option<&[f64]>, y: &[f64]) -> Vec<f64> {
    let (m, k) = (y.len(), cols.len());
    let sw = weights.map_or_else(|| vec![1.0; m], |w| w.iter().map(|v| v.sqrt()).collect());
    let qr = faer::Mat::from_fn(m, k, |i, j| sw[i] * cols[j][i]).col_piv_qr();
    let (q, r) = (qr.compute_thin_Q(), qr.R());
    let max_d = (0..k.min(m)).map(|i| r[(i, i)].abs()).fold(0.0, f64::max);
    let rank = (0..k.min(m))
        .take_while(|&i| r[(i, i)].abs() > 1e-12 * max_d.max(1.0))
        .count();
    let yw: Vec<f64> = (0..m).map(|i| sw[i] * y[i]).collect();
    let coeff: Vec<f64> = (0..rank)
        .map(|j| (0..m).map(|i| q[(i, j)] * yw[i]).sum())
        .collect();
    (0..m)
        .map(|i| (yw[i] - (0..rank).map(|j| q[(i, j)] * coeff[j]).sum::<f64>()) / sw[i])
        .collect()
}

fn rel_l2_err(got: &[f64], exp: &[f64]) -> f64 {
    let num = got
        .iter()
        .zip(exp)
        .map(|(&g, &e)| (g - e).powi(2))
        .sum::<f64>()
        .sqrt();
    let den = exp.iter().map(|&e| e * e).sum::<f64>().sqrt().max(1.0);
    num / den
}

pub(crate) fn run(runner: &mut CovRunner) -> Result<(), String> {
    let err_s = |e: linearspan::Error| e.to_string();

    // 1. Live differential oracle: WeightedOrthogonalProjector incremental 1-column append.
    let (m_wop, num_blocks, k_full, k_rhs) = (72_usize, 8_usize, 8_usize, 4_usize);
    let block_ids: Vec<usize> = (0..m_wop).map(|i| (i * 5 + 1) % num_blocks).collect();
    let weights_wop: Vec<f64> = (0..m_wop)
        .map(|i| 0.5 + 0.25 * ((i * 7 + 3) % 11) as f64)
        .collect();
    let x_base = gen_dense(m_wop, k_full, 6201);
    let x_aug = Mat::from_fn(m_wop, k_full + 1, |i, j| {
        if j < k_full {
            x_base[(i, j)]
        } else {
            1.5 * x_base[(i, 0)] - 0.75 * x_base[(i, 1)]
        }
    });
    let cols_wop = mat_cols(&x_aug);
    let ind = IndicatorSubspace::Partition {
        block_ids: &block_ids,
        num_blocks,
    };

    let wop_batch =
        WeightedOrthogonalProjector::build(m_wop, ind, Some(&weights_wop), x_aug.as_ref(), None)
            .map_err(err_s)?;
    let mut wop = WeightedOrthogonalProjector::with_capacity(
        m_wop,
        ind,
        Some(&weights_wop),
        k_full + 2,
        None,
    )
    .map_err(err_s)?;
    let ws_bytes = WeightedOrthogonalProjector::append_col_workspace_bytes(m_wop, k_full + 2)
        .map_err(err_s)?
        .max(wop_batch.workspace_bytes())
        .max(
            wop_batch
                .project_mat_workspace_bytes(k_rhs)
                .map_err(err_s)?,
        );
    let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(err_s)?;

    for (j, col) in cols_wop.iter().enumerate() {
        let accepted = wop.append_col_in_place(col, &mut ws).map_err(err_s)?;
        if (j < k_full) != accepted {
            return Err(format!(
                "append_col_in_place[{j}] unexpected accept={accepted}"
            ));
        }
    }
    if wop.basis_rank() != wop_batch.basis_rank()
        || wop.capacity_cols() != k_full + 2
        || wop.tolerance() <= 0.0
    {
        return Err("WeightedOrthogonalProjector append metadata mismatch".into());
    }

    let (y_wop, ym_wop) = (gen_col(m_wop, 6202), gen_dense(m_wop, k_rhs, 6203));
    let yp_batch = wop_batch.project(y_wop.as_slice()).map_err(err_s)?;
    let yp_inc = wop.project(y_wop.as_slice()).map_err(err_s)?;
    let ym_batch = wop_batch.project_mat(ym_wop.as_ref()).map_err(err_s)?;
    let ym_inc = wop.project_mat(ym_wop.as_ref()).map_err(err_s)?;

    wop.reset();
    for col in &cols_wop {
        let _ = wop
            .append_col_in_place_with_frame(col, ws.scope())
            .map_err(err_s)?;
    }
    let yp_frame = wop.project(y_wop.as_slice()).map_err(err_s)?;
    let wop_bit_ok = (0..m_wop).all(|i| {
        yp_inc[i].to_bits() == yp_batch[i].to_bits()
            && yp_frame[i].to_bits() == yp_batch[i].to_bits()
    }) && (0..k_rhs)
        .all(|j| (0..m_wop).all(|i| ym_inc[(i, j)].to_bits() == ym_batch[(i, j)].to_bits()));

    let mut span_cols: Vec<Vec<f64>> = (0..num_blocks)
        .map(|b| {
            (0..m_wop)
                .map(|i| if block_ids[i] == b { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    span_cols.extend(cols_wop.iter().take(k_full).cloned());
    let err_wop = rel_l2_err(
        yp_inc.as_slice(),
        &faer_weighted_project(&span_cols, Some(&weights_wop), y_wop.as_slice()),
    );
    check_tol(
        "WeightedOrthogonalProjector append oracle",
        err_wop,
        DENSE_TOL,
    )?;
    runner.record_oracle(
        "WeightedOrthogonalProjector incremental append (0-ULP + QR oracle)",
        format!("rel_err={err_wop:.3e}, 0ulp_parity={wop_bit_ok}"),
        err_wop,
        DENSE_TOL,
        wop_bit_ok,
    );

    // 2. Live differential oracle: CertifiedMgs2Projector (all 14 tracked numerical methods).
    let (m_cert, r_cert) = (96_usize, 8_usize);
    let w_cert: Vec<f64> = (0..m_cert)
        .map(|i| 0.5 + 0.125 * ((i * 11 + 5) % 17) as f64)
        .collect();
    let b_full = gen_dense(m_cert, r_cert, 6210);
    let b_aug = Mat::from_fn(m_cert, r_cert + 1, |i, j| {
        if j < r_cert {
            b_full[(i, j)]
        } else {
            2.0 * b_full[(i, 0)] - 0.5 * b_full[(i, 2)]
        }
    });
    let b_cols = mat_cols(&b_aug);
    let (y_cert, ym_cert) = (gen_col(m_cert, 6211), gen_dense(m_cert, k_rhs, 6212));

    let cert_b = CertifiedMgs2Projector::build(m_cert, Some(&w_cert), b_aug.as_ref(), None)
        .map_err(err_s)?;
    let cert_fr =
        CertifiedMgs2Projector::build_full_rank(m_cert, Some(&w_cert), b_full.as_ref(), None)
            .map_err(err_s)?;
    let mut cert = CertifiedMgs2Projector::with_capacity(m_cert, Some(&w_cert), r_cert + 2, None)
        .map_err(err_s)?;

    let cert_ws_bytes = CertifiedMgs2Projector::append_col_workspace_bytes(m_cert, r_cert + 2)
        .map_err(err_s)?
        .max(cert_b.workspace_bytes())
        .max(cert_b.project_mat_workspace_bytes(k_rhs).map_err(err_s)?);
    let mut ws_c = Workspace::with_capacity_bytes(cert_ws_bytes).map_err(err_s)?;

    for (j, col) in b_cols.iter().enumerate() {
        let st = cert.append_col_in_place(col, &mut ws_c).map_err(err_s)?;
        let ok = if j < r_cert {
            matches!(st, Mgs2ColStatus::Accepted { basis_col, .. } if basis_col == j)
        } else {
            !st.is_accepted()
        };
        if !ok {
            return Err(format!(
                "CertifiedMgs2Projector status[{j}] mismatch: {st:?}"
            ));
        }
    }
    cert.reset();
    for col in &b_cols {
        cert.append_col_in_place_with_frame(col, ws_c.scope())
            .map_err(err_s)?;
    }

    let p_alloc = cert_b.project(y_cert.as_slice()).map_err(err_s)?;
    let (mut p_ip, mut p_frame) = (y_cert.as_slice().to_vec(), y_cert.as_slice().to_vec());
    cert.project_in_place(&mut p_ip, &mut ws_c).map_err(err_s)?;
    cert_fr
        .project_in_place_with_frame(&mut p_frame, ws_c.scope())
        .map_err(err_s)?;

    let (pc_alloc, dc_alloc) = cert_b.project_certified(y_cert.as_slice()).map_err(err_s)?;
    let (mut pc_ip, mut dc_ip) = (y_cert.as_slice().to_vec(), vec![0.0_f64; m_cert]);
    cert.project_certified_in_place(&mut pc_ip, &mut dc_ip, &mut ws_c)
        .map_err(err_s)?;
    let (mut pc_frame, mut dc_frame) = (y_cert.as_slice().to_vec(), vec![0.0_f64; m_cert]);
    cert_fr
        .project_certified_in_place_with_frame(&mut pc_frame, &mut dc_frame, ws_c.scope())
        .map_err(err_s)?;

    let pm_alloc = cert_b.project_mat(ym_cert.as_ref()).map_err(err_s)?;
    let (mut pm_into, mut pm_frame) = (Mat::zeros(m_cert, k_rhs), Mat::zeros(m_cert, k_rhs));
    cert.project_mat_into(ym_cert.as_ref(), pm_into.as_mut(), &mut ws_c)
        .map_err(err_s)?;
    cert_fr
        .project_mat_into_with_frame(ym_cert.as_ref(), pm_frame.as_mut(), ws_c.scope())
        .map_err(err_s)?;

    let mut cert_bit_ok = cert.basis_rank() == r_cert
        && cert_b.build_col_statuses().len() == r_cert + 1
        && cert.r_factor().shape() == (r_cert, r_cert)
        && cert.r_inv_factor().shape() == (r_cert, r_cert)
        && cert.row_leverage_sq().len() == m_cert
        && cert.orthogonality_defect().is_finite()
        && cert.r_inv_norm_bound().is_finite()
        && cert.r_inv_norm_bound() > 0.0
        && (0..m_cert).all(|i| {
            let b = p_alloc[i].to_bits();
            p_ip[i].to_bits() == b
                && p_frame[i].to_bits() == b
                && pc_alloc[i].to_bits() == b
                && pc_ip[i].to_bits() == b
                && pc_frame[i].to_bits() == b
                && dc_ip[i].to_bits() == dc_alloc[i].to_bits()
                && dc_frame[i].to_bits() == dc_alloc[i].to_bits()
        });
    for j in 0..k_rhs {
        let col_j: Vec<f64> = (0..m_cert).map(|i| ym_cert[(i, j)]).collect();
        let single_j = cert.project(&col_j).map_err(err_s)?;
        cert_bit_ok &= (0..m_cert).all(|i| {
            let b = single_j[i].to_bits();
            pm_alloc[(i, j)].to_bits() == b
                && pm_into[(i, j)].to_bits() == b
                && pm_frame[(i, j)].to_bits() == b
        });
    }

    let err_cert = rel_l2_err(
        p_alloc.as_slice(),
        &faer_weighted_project(&b_cols[..r_cert], Some(&w_cert), y_cert.as_slice()),
    );
    check_tol("CertifiedMgs2Projector oracle", err_cert, DENSE_TOL)?;
    runner.record_oracle(
        "CertifiedMgs2Projector (14 ops, 0-ULP + QR + bounds oracle)",
        format!(
            "rel_err={err_cert:.3e}, phi_q={:.2e}, omega_r={:.2e}, 0ulp={cert_bit_ok}",
            cert.orthogonality_defect(),
            cert.r_inv_norm_bound()
        ),
        err_cert,
        DENSE_TOL,
        cert_bit_ok,
    );

    // 3. Paired timing benchmarks covering all 17 new public numerical APIs.
    if runner.bench_enabled() {
        for &(m_b, inner) in &[(64_usize, 16_usize), (600_usize, 4_usize)] {
            let (k_b, nb) = (8_usize, 8_usize);
            let bids: Vec<usize> = (0..m_b).map(|i| (i * 5 + 1) % nb).collect();
            let wb: Vec<f64> = (0..m_b).map(|i| 0.5 + 0.1 * ((i % 7) as f64)).collect();
            let xb = gen_dense(m_b, k_b, 6220 + m_b as u64);
            let cols_b: Vec<Vec<f64>> = (0..k_b)
                .map(|j| (0..m_b).map(|i| xb[(i, j)]).collect())
                .collect();
            let ind_b = IndicatorSubspace::Partition {
                block_ids: &bids,
                num_blocks: nb,
            };
            let mut wop_b =
                WeightedOrthogonalProjector::with_capacity(m_b, ind_b, Some(&wb), k_b, None)
                    .map_err(err_s)?;
            let b_bytes = WeightedOrthogonalProjector::build_workspace_bytes(m_b, nb, k_b)
                .map_err(err_s)?
                .max(
                    WeightedOrthogonalProjector::append_col_workspace_bytes(m_b, k_b)
                        .map_err(err_s)?,
                );
            let mut ws_inc = Workspace::with_capacity_bytes(b_bytes).map_err(err_s)?;
            let mut ws_reb = Workspace::with_capacity_bytes(b_bytes).map_err(err_s)?;

            let (t_inc, t_reb) = pair(
                2,
                6,
                inner,
                || {
                    wop_b.reset();
                    for col in &cols_b {
                        let _ = wop_b
                            .append_col_in_place_with_frame(black_box(col), ws_inc.scope())
                            .map_err(err_s)?;
                    }
                    black_box(wop_b.basis_rank());
                    Ok(())
                },
                || {
                    for step in 1..=k_b {
                        let prefix = xb.as_ref().submatrix(0, 0, m_b, step).map_err(err_s)?;
                        let (view, _) = WeightedOrthogonalProjector::build_into(
                            m_b,
                            ind_b,
                            Some(&wb),
                            black_box(prefix),
                            None,
                            ws_reb.scope(),
                        )
                        .map_err(err_s)?;
                        black_box(view.basis_rank());
                    }
                    Ok(())
                },
            )?;
            runner.record_bench(
                &format!("WeightedOrthogonalProjector K=8 append vs rebuild m={m_b}"),
                t_inc,
                t_reb,
                Baseline::Faer,
            );
        }

        let (m_c, r_c, k_c) = (600_usize, 8_usize, 4_usize);
        let wc: Vec<f64> = (0..m_c).map(|i| 0.75 + 0.05 * ((i % 11) as f64)).collect();
        let bc = gen_dense(m_c, r_c, 6230);
        let bc_cols = mat_cols(&bc);
        let (yc, ymc, bc_f) = (
            gen_col(m_c, 6231),
            gen_dense(m_c, k_c, 6232),
            ls_to_faer(bc.as_ref()),
        );

        let c_bytes = CertifiedMgs2Projector::append_col_workspace_bytes(m_c, r_c)
            .map_err(err_s)?
            .max(CertifiedMgs2Projector::mat_project_workspace_bytes(r_c, k_c).map_err(err_s)?);
        let mut ws_b = Workspace::with_capacity_bytes(c_bytes).map_err(err_s)?;
        let (mut y_buf, mut d_buf, mut ym_out) =
            (vec![0.0_f64; m_c], vec![0.0_f64; m_c], Mat::zeros(m_c, k_c));

        let (t_ls, t_faer) = pair(
            1,
            6,
            2,
            || {
                let mut wop_s = WeightedOrthogonalProjector::with_capacity(
                    m_c,
                    IndicatorSubspace::None,
                    Some(&wc),
                    r_c,
                    None,
                )
                .map_err(err_s)?;
                let _ = wop_s
                    .append_col_in_place(black_box(&bc_cols[0]), &mut ws_b)
                    .map_err(err_s)?;

                let cb =
                    CertifiedMgs2Projector::build(m_c, Some(&wc), black_box(bc.as_ref()), None)
                        .map_err(err_s)?;
                let cfr = CertifiedMgs2Projector::build_full_rank(
                    m_c,
                    Some(&wc),
                    black_box(bc.as_ref()),
                    None,
                )
                .map_err(err_s)?;
                let mut cc = CertifiedMgs2Projector::with_capacity(m_c, Some(&wc), r_c, None)
                    .map_err(err_s)?;
                let _ = cc
                    .append_col_in_place(black_box(&bc_cols[0]), &mut ws_b)
                    .map_err(err_s)?;
                for col in &bc_cols[1..] {
                    let _ = cc
                        .append_col_in_place_with_frame(black_box(col), ws_b.scope())
                        .map_err(err_s)?;
                }

                let p0 = cb.project(black_box(yc.as_slice())).map_err(err_s)?;
                y_buf.copy_from_slice(yc.as_slice());
                cc.project_in_place(&mut y_buf, &mut ws_b).map_err(err_s)?;
                y_buf.copy_from_slice(yc.as_slice());
                cfr.project_in_place_with_frame(&mut y_buf, ws_b.scope())
                    .map_err(err_s)?;

                let (pc0, dc0) = cb
                    .project_certified(black_box(yc.as_slice()))
                    .map_err(err_s)?;
                y_buf.copy_from_slice(yc.as_slice());
                cc.project_certified_in_place(&mut y_buf, &mut d_buf, &mut ws_b)
                    .map_err(err_s)?;
                y_buf.copy_from_slice(yc.as_slice());
                cfr.project_certified_in_place_with_frame(&mut y_buf, &mut d_buf, ws_b.scope())
                    .map_err(err_s)?;

                let pm0 = cb.project_mat(black_box(ymc.as_ref())).map_err(err_s)?;
                cc.project_mat_into(black_box(ymc.as_ref()), ym_out.as_mut(), &mut ws_b)
                    .map_err(err_s)?;
                cfr.project_mat_into_with_frame(
                    black_box(ymc.as_ref()),
                    ym_out.as_mut(),
                    ws_b.scope(),
                )
                .map_err(err_s)?;

                black_box((
                    wop_s.basis_rank(),
                    p0,
                    pc0,
                    dc0,
                    pm0,
                    &y_buf,
                    &d_buf,
                    &ym_out,
                ));
                Ok(())
            },
            || {
                let q = black_box(&bc_f).qr().compute_thin_Q();
                black_box(q);
                Ok(())
            },
        )?;
        runner.record_bench(
            "CertifiedMgs2Projector all 14 ops m=600 r=8",
            t_ls,
            t_faer,
            Baseline::Faer,
        );

        // Granular per-operation size-gradient sweep for CertifiedMgs2Projector
        // (unweighted + weighted across m in {64, 600, 2000}, r in {8, 16}).
        for &(m_s, r_s, weighted, inner_p) in &[
            (64_usize, 8_usize, false, 64_usize),
            (600, 8, false, 16),
            (600, 8, true, 16),
            (2000, 8, false, 4),
            (2000, 16, true, 2),
        ] {
            let tag = if weighted { "W" } else { "U" };
            let ws_vec: Vec<f64> = (0..m_s).map(|i| 0.75 + 0.05 * ((i % 11) as f64)).collect();
            let w_opt = weighted.then_some(ws_vec.as_slice());
            let b_s = gen_dense(m_s, r_s, 6240 + (m_s + r_s) as u64);
            let b_cols = mat_cols(&b_s);
            let y_s = gen_col(m_s, 6250 + m_s as u64);
            let ym_s = gen_dense(m_s, 4, 6260 + m_s as u64);
            let bytes = CertifiedMgs2Projector::append_col_workspace_bytes(m_s, r_s)
                .map_err(err_s)?
                .max(CertifiedMgs2Projector::mat_project_workspace_bytes(r_s, 4).map_err(err_s)?);
            let mut ws_s = Workspace::with_capacity_bytes(bytes).map_err(err_s)?;
            let mut ws_ref = Workspace::with_capacity_bytes(bytes).map_err(err_s)?;
            let mut proj_s =
                CertifiedMgs2Projector::with_capacity(m_s, w_opt, r_s, None).map_err(err_s)?;

            let (t_app, t_wop) = pair(
                1,
                6,
                (inner_p / 4).max(1),
                || {
                    proj_s.reset();
                    for col in &b_cols {
                        let _ = proj_s
                            .append_col_in_place(black_box(col), &mut ws_s)
                            .map_err(err_s)?;
                    }
                    black_box(proj_s.orthogonality_defect());
                    Ok(())
                },
                || {
                    let mut wop = WeightedOrthogonalProjector::with_capacity(
                        m_s,
                        IndicatorSubspace::None,
                        w_opt,
                        r_s,
                        None,
                    )
                    .map_err(err_s)?;
                    for col in &b_cols {
                        let _ = wop
                            .append_col_in_place(black_box(col), &mut ws_ref)
                            .map_err(err_s)?;
                    }
                    black_box(wop.basis_rank());
                    Ok(())
                },
            )?;
            runner.record_bench(
                &format!("CertifiedMgs2 append_col {tag} m={m_s} r={r_s}"),
                t_app,
                t_wop,
                Baseline::SelfRef,
            );

            // Populate proj_s once for apply benchmarks.
            proj_s.reset();
            for col in &b_cols {
                let _ = proj_s.append_col_in_place(col, &mut ws_s).map_err(err_s)?;
            }
            let wop_ref = WeightedOrthogonalProjector::build(
                m_s,
                IndicatorSubspace::None,
                w_opt,
                b_s.as_ref(),
                None,
            )
            .map_err(err_s)?;
            let (mut y_p, mut y_ref, mut y_c, mut d_c) = (
                vec![0.0_f64; m_s],
                vec![0.0_f64; m_s],
                vec![0.0_f64; m_s],
                vec![0.0_f64; m_s],
            );
            let (mut ym_o, mut ym_ref) = (Mat::zeros(m_s, 4), Mat::zeros(m_s, 4));

            let (t_proj, t_wproj) = pair(
                1,
                6,
                inner_p,
                || {
                    y_p.copy_from_slice(black_box(y_s.as_slice()));
                    proj_s
                        .project_in_place(&mut y_p, &mut ws_s)
                        .map_err(err_s)?;
                    black_box(&y_p);
                    Ok(())
                },
                || {
                    y_ref.copy_from_slice(black_box(y_s.as_slice()));
                    wop_ref
                        .project_in_place(&mut y_ref, &mut ws_ref)
                        .map_err(err_s)?;
                    black_box(&y_ref);
                    Ok(())
                },
            )?;
            runner.record_bench(
                &format!("CertifiedMgs2 project_ip {tag} m={m_s} r={r_s}"),
                t_proj,
                t_wproj,
                Baseline::SelfRef,
            );

            let (t_cert, t_proj2) = pair(
                1,
                6,
                inner_p,
                || {
                    y_c.copy_from_slice(black_box(y_s.as_slice()));
                    proj_s
                        .project_certified_in_place(&mut y_c, &mut d_c, &mut ws_s)
                        .map_err(err_s)?;
                    black_box((&y_c, &d_c));
                    Ok(())
                },
                || {
                    y_p.copy_from_slice(black_box(y_s.as_slice()));
                    proj_s
                        .project_in_place(&mut y_p, &mut ws_ref)
                        .map_err(err_s)?;
                    black_box(&y_p);
                    Ok(())
                },
            )?;
            runner.record_bench(
                &format!("CertifiedMgs2 proj_cert_ip {tag} m={m_s} r={r_s}"),
                t_cert,
                t_proj2,
                Baseline::SelfRef,
            );

            let (t_mat, t_wmat) = pair(
                1,
                6,
                (inner_p / 2).max(1),
                || {
                    proj_s
                        .project_mat_into(black_box(ym_s.as_ref()), ym_o.as_mut(), &mut ws_s)
                        .map_err(err_s)?;
                    black_box(&ym_o);
                    Ok(())
                },
                || {
                    wop_ref
                        .project_mat_into(black_box(ym_s.as_ref()), ym_ref.as_mut(), &mut ws_ref)
                        .map_err(err_s)?;
                    black_box(&ym_ref);
                    Ok(())
                },
            )?;
            runner.record_bench(
                &format!("CertifiedMgs2 proj_mat k=4 {tag} m={m_s} r={r_s}"),
                t_mat,
                t_wmat,
                Baseline::SelfRef,
            );
        }
    }

    Ok(())
}
