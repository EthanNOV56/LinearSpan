//! Wave 4 independent NumPy/SciPy differential fixtures (`LowRankWoodbury` `#35`).

use linearspan::{LowRankWoodbury, Mat, Par, Workspace};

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

        Ok(())
    }
}
