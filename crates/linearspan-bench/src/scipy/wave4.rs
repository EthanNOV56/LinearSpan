//! Wave 4 independent NumPy/SciPy differential fixtures (`LowRankWoodbury` `#35`,
//! `WeightedOrthogonalProjector` `#36`).

use linearspan::{
    IndicatorSubspace, LowRankWoodbury, Mat, Par, WeightedOrthogonalProjector, Workspace,
};

use crate::data::{gen_col, gen_dense, gen_spd};

use super::Fixtures;

impl Fixtures {
    pub(super) fn wave4_scipy(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut ws = Workspace::new();

        // 1. LowRankWoodbury::factor_low_rank_plus_diag[_with_par] across:
        //    - moderate kappa(D) (N=64, r=12, k_rhs=5) [Capacitance Cholesky fast path]
        //    - high-contrast kappa(D)=1e8 (N=80, r=16, k_rhs=4) [StabilizedQr path]
        //    - rank-deficient duplicate-row B (N=48, r=10, k_rhs=3)
        //    - r > N (N=6, r=10, k_rhs=3)
        for (idx, (n, r, k_rhs, kappa, dup_rows)) in [
            (64_usize, 12_usize, 5_usize, 10.0_f64, false),
            (80, 16, 4, 1e8, false),
            (48, 10, 3, 250.0, true),
            (6, 10, 3, 1e6, false),
        ]
        .into_iter()
        .enumerate()
        {
            let diag: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 17 + 5) % n) as f64 / ((n - 1).max(1) as f64);
                    kappa.powf(t)
                })
                .collect();
            let scale = 1.0 / (n as f64).sqrt();
            let raw_b = gen_dense(r, n, 4101 + idx as u64 * 10);
            let mut b = Mat::from_fn(r, n, |i, j| raw_b[(i, j)] * scale);
            if dup_rows {
                for j in 0..n {
                    b[(0, j)] = 0.0;
                    b[(8, j)] = b[(1, j)];
                    b[(9, j)] = 2.0 * b[(2, j)] - b[(3, j)];
                }
            }
            let alpha = 1.85;
            let rhs = gen_col(n, 4102 + idx as u64 * 10);
            let rhs_mat = gen_dense(n, k_rhs, 4103 + idx as u64 * 10);

            let wb_auto = LowRankWoodbury::factor_low_rank_plus_diag(alpha, b.as_ref(), &diag)?;
            let wb_seq = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                alpha,
                b.as_ref(),
                &diag,
                Par::Seq,
            )?;
            let wb_4t = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
                alpha,
                b.as_ref(),
                &diag,
                Par::Threads(4),
            )?;
            if wb_seq.log_det().to_bits() != wb_4t.log_det().to_bits() {
                return Err(
                    "LowRankWoodbury::factor_low_rank_plus_diag 1T vs 4T log_det mismatch".into(),
                );
            }

            let sol = wb_auto.solve(rhs.as_slice())?;
            let mut sol_ip = rhs.as_slice().to_vec();
            wb_seq.solve_in_place(&mut sol_ip, &mut ws)?;
            let sol_mat = wb_auto.solve_mat(rhs_mat.as_ref())?;
            let mut sol_mat_in = Mat::zeros(n, k_rhs);
            wb_4t.solve_mat_into(rhs_mat.as_ref(), sol_mat_in.as_mut(), &mut ws)?;
            if !crate::oracles::check_bitwise_eq_mat(sol_mat.as_ref(), sol_mat_in.as_ref()) {
                return Err(
                    "LowRankWoodbury solve_mat vs solve_mat_into(4T) bitwise mismatch".into(),
                );
            }

            self.vector(&[alpha]);
            self.vector(&diag);
            self.matrix(b.as_ref());
            self.vector(rhs.as_slice());
            self.matrix(rhs_mat.as_ref());
            self.vector(sol.as_slice());
            self.vector(&sol_ip);
            self.matrix(sol_mat.as_ref());
            self.matrix(sol_mat_in.as_ref());
            self.vector(&[wb_auto.log_det()]);
        }

        // 2. LowRankWoodbury::factor_general[_with_par] (D + U M U^T) with non-identity SPD M
        //    (det(M) << 1 and det(M) >> 1) across moderate kappa(D) and kappa(D)=1e8.
        for (idx, (n, r, k_rhs, kappa, m_scale)) in [
            (64_usize, 10_usize, 4_usize, 12.0_f64, 3.7_f64),
            (80, 14, 4, 1e8, 0.23),
        ]
        .into_iter()
        .enumerate()
        {
            let diag: Vec<f64> = (0..n)
                .map(|i| {
                    let t = ((i * 13 + 3) % n) as f64 / ((n - 1) as f64);
                    kappa.powf(t)
                })
                .collect();
            let u_scale = 1.0 / (n as f64).sqrt();
            let raw_u = gen_dense(n, r, 4201 + idx as u64 * 10);
            let u = Mat::from_fn(n, r, |i, j| raw_u[(i, j)] * u_scale);
            let raw_m = gen_spd(r, 4202 + idx as u64 * 10);
            let m = Mat::from_fn(r, r, |i, j| raw_m[(i, j)] * m_scale);
            let rhs = gen_col(n, 4203 + idx as u64 * 10);
            let rhs_mat = gen_dense(n, k_rhs, 4204 + idx as u64 * 10);

            let wb_auto = LowRankWoodbury::factor_general(&diag, u.as_ref(), m.as_ref())?;
            let wb_seq =
                LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m.as_ref(), Par::Seq)?;
            let wb_4t = LowRankWoodbury::factor_general_with_par(
                &diag,
                u.as_ref(),
                m.as_ref(),
                Par::Threads(4),
            )?;
            if wb_seq.log_det().to_bits() != wb_4t.log_det().to_bits() {
                return Err("LowRankWoodbury::factor_general 1T vs 4T log_det mismatch".into());
            }

            let sol = wb_auto.solve(rhs.as_slice())?;
            let mut sol_ip = rhs.as_slice().to_vec();
            wb_seq.solve_in_place(&mut sol_ip, &mut ws)?;
            let sol_mat = wb_auto.solve_mat(rhs_mat.as_ref())?;
            let mut sol_mat_in = Mat::zeros(n, k_rhs);
            wb_4t.solve_mat_into(rhs_mat.as_ref(), sol_mat_in.as_mut(), &mut ws)?;

            self.vector(&diag);
            self.matrix(u.as_ref());
            self.matrix(m.as_ref());
            self.vector(rhs.as_slice());
            self.matrix(rhs_mat.as_ref());
            self.vector(sol.as_slice());
            self.vector(&sol_ip);
            self.matrix(sol_mat.as_ref());
            self.matrix(sol_mat_in.as_ref());
            self.vector(&[wb_auto.log_det()]);
        }

        // 3. WeightedOrthogonalProjector (`#36`) across:
        //    - None (unweighted, full-rank, m=72, k=10, k_rhs=4)
        //    - Constant (weighted kappa(W)=1e4, m=72, k=10, k_rhs=4)
        //    - Partition (weighted kappa(W)=1e6, kappa(X)=1e8, m=96, B=16 with empty & singleton
        //      blocks, k=10, k_rhs=5)
        //    - Partition collinear + piecewise-constant + k=0 edge cases (m=80, B=12, k=10, k_rhs=3)
        for (case_id, m, num_blocks, k, k_rhs, kappa_x, kappa_w, rank_def) in [
            (
                0_usize, 72_usize, 0_usize, 10_usize, 4_usize, 10.0_f64, 1.0_f64, false,
            ),
            (1, 72, 1, 10, 4, 50.0, 1e4, false),
            (2, 96, 16, 10, 5, 1e8, 1e6, false),
            (3, 80, 12, 10, 3, 25.0, 100.0, true),
            (4, 60, 10, 0, 4, 1.0, 50.0, false),
        ] {
            // Build block_ids: for num_blocks >= 2 include 2 empty blocks (1, 5) and 2 singleton
            // blocks (3 at row 0, 7 at row 1).
            let block_ids: Vec<usize> = if num_blocks <= 1 {
                vec![0; m]
            } else {
                (0..m)
                    .map(|i| match i {
                        0 => 3 % num_blocks,
                        1 => 7 % num_blocks,
                        _ => {
                            let mut b = (i * 7 + 2) % num_blocks;
                            if b == 1 || b == 5 || b == (3 % num_blocks) || b == (7 % num_blocks) {
                                b = (b + 2) % num_blocks;
                                if b == 1
                                    || b == 5
                                    || b == (3 % num_blocks)
                                    || b == (7 % num_blocks)
                                {
                                    b = 0;
                                }
                            }
                            b
                        }
                    })
                    .collect()
            };

            let weights: Vec<f64> = (0..m)
                .map(|i| {
                    if kappa_w == 1.0 {
                        1.0
                    } else {
                        let t = ((i * 17 + 3) % m) as f64 / ((m - 1) as f64);
                        kappa_w.powf(t - 0.5)
                    }
                })
                .collect();

            let w_sum_sqrt = weights.iter().sum::<f64>().sqrt();
            let block_scale = 1.5 / (w_sum_sqrt * (num_blocks.max(1) as f64));

            // Build X with controlled singular spectrum kappa_x (and collinear/piecewise-constant
            // columns when `rank_def` is set). Scale the piecewise-constant block shift by the
            // scalar `block_scale` so it remains strictly constant within each block while keeping
            // ||P_E^W X||_W = O(1) so kappa_W([E D_E^{-1/2}, X]) == kappa_x.
            let mut x = if k == 0 {
                Mat::zeros(m, 0)
            } else {
                let u_f =
                    crate::data::ls_to_faer(gen_dense(m, k, 4301 + case_id as u64 * 10).as_ref())
                        .qr()
                        .compute_thin_Q();
                let v_f =
                    crate::data::ls_to_faer(gen_dense(k, k, 4302 + case_id as u64 * 10).as_ref())
                        .qr()
                        .compute_thin_Q();
                Mat::from_fn(m, k, |i, j| {
                    let mut val = 0.0_f64;
                    for l in 0..k {
                        let sv = kappa_x.powf(-(l as f64) / ((k - 1).max(1) as f64));
                        val += u_f[(i, l)] * sv * v_f[(j, l)];
                    }
                    val / weights[i].sqrt() + block_scale * ((block_ids[i] + 1) as f64)
                })
            };
            if rank_def && k >= 6 {
                for i in 0..m {
                    // Piecewise-constant on partition blocks
                    x[(i, 2)] = block_scale * ((block_ids[i] as f64) * 3.25 - 1.5);
                    // Exact duplicate
                    x[(i, 5)] = x[(i, 0)];
                    // Linear combination of basis columns + block indicator
                    x[(i, 8)] = 1.75 * x[(i, 1)] - 0.5 * x[(i, 3)]
                        + 2.0 * block_scale * (block_ids[i] as f64);
                }
            }

            let indicator = match case_id {
                0 => IndicatorSubspace::None,
                1 => IndicatorSubspace::Constant,
                _ => IndicatorSubspace::Partition {
                    block_ids: &block_ids,
                    num_blocks,
                },
            };
            let w_opt = if case_id == 0 {
                None
            } else {
                Some(weights.as_slice())
            };

            let y_raw = gen_col(m, 4303 + case_id as u64 * 10);
            // Add large in-subspace signal so projection experiences real cancellation
            let y_vec: Vec<f64> = (0..m)
                .map(|i| {
                    let mut s = y_raw[i] + 2.5 * (block_ids[i] as f64 + 1.0);
                    if k > 0 {
                        s += 1.5 * x[(i, 0)];
                    }
                    s
                })
                .collect();
            let y_mat = gen_dense(m, k_rhs, 4304 + case_id as u64 * 10);

            let proj = WeightedOrthogonalProjector::build(m, indicator, w_opt, x.as_ref(), None)?;
            let yp = proj.project(&y_vec)?;
            let mut yp_ip = y_vec.clone();
            proj.project_in_place(&mut yp_ip, &mut ws)?;
            let ym = proj.project_mat(y_mat.as_ref())?;
            let mut ym_into = Mat::from_fn_row_major(m, k_rhs, |_, _| 0.0);
            proj.project_mat_into(y_mat.as_ref(), ym_into.as_mut(), &mut ws)?;

            // Build dense E matrix (m x num_blocks) for SciPy reference
            let e_mat = if num_blocks == 0 {
                Mat::zeros(m, 0)
            } else {
                Mat::from_fn(
                    m,
                    num_blocks,
                    |i, b| {
                        if block_ids[i] == b { 1.0 } else { 0.0 }
                    },
                )
            };

            self.vector(&weights);
            if num_blocks > 0 {
                self.matrix(e_mat.as_ref());
            }
            if k > 0 {
                self.matrix(x.as_ref());
            }
            self.vector(&y_vec);
            self.matrix(y_mat.as_ref());
            self.vector(yp.as_slice());
            self.vector(&yp_ip);
            self.matrix(ym.as_ref());
            self.matrix(ym_into.as_ref());
            self.vector(&[
                proj.indicator_rank() as f64,
                proj.basis_rank() as f64,
                proj.subspace_rank() as f64,
                proj.complement_dim() as f64,
            ]);
        }

        Ok(())
    }
}
