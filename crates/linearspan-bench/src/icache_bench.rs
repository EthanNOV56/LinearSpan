//! Issue `#53` Item 3 interleaved multi-kernel cold-iCache benchmark (`--bench-icache` /
//! `--bench-icache-tsv`, also invoked from `--bench-pipelines[-tsv]`).
//!
//! Chains five distinct LinearSpan kernels data-dependently over `STEPS = 16` iterations in
//! `Par::Seq` with an L1d/L2-resident working set (`~37 KiB` data vs `> 160 KiB` active `.text`)
//! sharing ONE `Workspace` (verified stable with zero heap reallocations):
//!   1. `SmallQr::solve_ls_into_with_frame` (`44x7`)
//!   2. `WeightedOrthogonalProjectorView` (`m=96, g=12` compact groups, `k=6, nrhs=4` +
//!      1-vec `project_in_place_with_frame`, rebuilding via `build_into` every 4th step)
//!   3. `Cholesky::factor_in_place` + `Cholesky::solve_with_factor_into` (`n=52 > CHOL_NB=48`)
//!   4. `trsm_lower_left_in_place` + `trsm_lower_t_right_in_place` (`36x10` / `10x36`)
//!   5. `linearspan_vml::{log1p_f64_in_place, exp_f64_in_place}` (`len=96`), feeding
//!      `1e-9 * vml[step]` into the next step.

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::fmt::Display;
use std::hint::black_box;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::{factor as faer_llt, solve as faer_llt_solve};
use faer::linalg::matmul as faer_matmul;
use faer::linalg::qr::no_pivoting::{factor as faer_qr_factor, solve as faer_qr_solve};
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat as FMat, MatRef as FMatRef, Par as FPar, Spec};
use linearspan::{
    Cholesky, Col, IndicatorSubspace, Mat, Par, SmallQr, WeightedOrthogonalProjector, Workspace,
    blas,
};
use linearspan_vml::{exp_f64_in_place, log1p_f64_in_place};

use crate::bench::fmt_time;
use crate::data::{
    gen_col, gen_dense, gen_spd, ls_to_faer, rel_frob_diff_ls_vs_faer, rel_vec_diff,
};
use crate::timing::{Timing, pair};

const STEPS: usize = 16;
const QR_M: usize = 44;
const QR_P: usize = 7;
const PROJ_M: usize = 96;
const PROJ_G: usize = 12;
const PROJ_K: usize = 6;
const PROJ_NRHS: usize = 4;
const CHOL_N: usize = 52;
const TRSM_N: usize = 36;
const TRSM_K: usize = 10;
const VML_N: usize = 96;
const PARITY_TOL: f64 = 1e-11;

const ICACHE_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

fn err_s(e: impl Display) -> String {
    e.to_string()
}

fn check_ws_stable(
    label: &str,
    c1: usize,
    ce: usize,
    c2_1: usize,
    c2_e: usize,
) -> Result<usize, String> {
    if c1 == ce && c2_1 == ce && c2_e == ce {
        Ok(ce)
    } else {
        Err(format!(
            "{label} Workspace not stable: {c1} -> {ce} -> {c2_1} -> {c2_e}"
        ))
    }
}

struct IcacheFixture {
    qr_a: Mat<f64>,
    qr_a_f: FMat<f64>,
    qr_b0: Col<f64>,
    block_ids: Vec<usize>,
    weights: Vec<f64>,
    sw: Vec<f64>,
    inv_block_w: Vec<f64>,
    proj_basis0: Mat<f64>,
    proj_ymat0: Mat<f64>,
    proj_yvec0: Vec<f64>,
    proj_ls_base: WeightedOrthogonalProjector,
    proj_f_base_zt: FMat<f64>,
    proj_f_base_qr: FMat<f64>,
    proj_f_base_coeff: FMat<f64>,
    spd0: Mat<f64>,
    chol_rhs0: Col<f64>,
    trsm_b0: Mat<f64>,
}

impl IcacheFixture {
    fn build() -> Result<Self, String> {
        let mut qr_a = gen_dense(QR_M, QR_P, 8301);
        for j in 0..QR_P {
            qr_a[(j, j)] += 4.0;
        }
        let qr_a_f = ls_to_faer(qr_a.as_ref());
        let qr_b0 = gen_col(QR_M, 8302);

        // 12 compact contiguous groups of 8 rows each (m = 96).
        let block_ids: Vec<usize> = (0..PROJ_M).map(|i| i / (PROJ_M / PROJ_G)).collect();
        let weights: Vec<f64> = (0..PROJ_M)
            .map(|i| 0.75 + 0.1 * ((i * 5 + 1) % 11) as f64)
            .collect();
        let sw: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
        let mut bw = vec![0.0_f64; PROJ_G];
        for (&b, &w) in block_ids.iter().zip(&weights) {
            bw[b] += w;
        }
        let inv_block_w: Vec<f64> = bw.into_iter().map(|s| 1.0 / s).collect();

        let proj_basis0 = gen_dense(PROJ_M, PROJ_K, 8303);
        let proj_ymat0 = gen_dense(PROJ_M, PROJ_NRHS, 8304);
        let proj_yvec0 = gen_col(PROJ_M, 8305).as_slice().to_vec();

        let proj_ls_base = WeightedOrthogonalProjector::build(
            PROJ_M,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks: PROJ_G,
            },
            Some(&weights),
            proj_basis0.as_ref(),
            None,
        )
        .map_err(err_s)?;

        let proj_bs = faer_qr_factor::recommended_block_size::<f64>(PROJ_M, PROJ_K);
        let mut proj_f_base_zt = FMat::zeros(PROJ_M, PROJ_K);
        let mut proj_f_base_qr = FMat::zeros(PROJ_M, PROJ_K);
        let mut proj_f_base_coeff = FMat::zeros(proj_bs, PROJ_K);
        let mut tmp_mem = MemBuffer::new(faer_qr_factor::qr_in_place_scratch::<f64>(
            PROJ_M,
            PROJ_K,
            proj_bs,
            FPar::Seq,
            Spec::default(),
        ));
        let mut sums = vec![0.0_f64; PROJ_G];
        factor_faer_projector(
            &block_ids,
            &weights,
            &sw,
            &inv_block_w,
            &ls_to_faer(proj_basis0.as_ref()),
            &mut proj_f_base_zt,
            &mut proj_f_base_qr,
            &mut proj_f_base_coeff,
            &mut sums,
            &mut tmp_mem,
        );

        let spd0 = gen_spd(CHOL_N, 8306);
        let chol_rhs0 = gen_col(CHOL_N, 8307);
        let trsm_b0 = gen_dense(TRSM_N, TRSM_K, 8308);

        Ok(Self {
            qr_a,
            qr_a_f,
            qr_b0,
            block_ids,
            weights,
            sw,
            inv_block_w,
            proj_basis0,
            proj_ymat0,
            proj_yvec0,
            proj_ls_base,
            proj_f_base_zt,
            proj_f_base_qr,
            proj_f_base_coeff,
            spd0,
            chol_rhs0,
            trsm_b0,
        })
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "pre-allocated faer projector factor helper avoids heap allocations in hot loop"
)]
fn factor_faer_projector(
    block_ids: &[usize],
    weights: &[f64],
    sw: &[f64],
    inv_block_w: &[f64],
    basis: &FMat<f64>,
    z_tilde: &mut FMat<f64>,
    qr_buf: &mut FMat<f64>,
    coeff: &mut FMat<f64>,
    sums: &mut [f64],
    mem: &mut MemBuffer,
) {
    for j in 0..PROJ_K {
        sums.fill(0.0);
        for (i, (&b, &w)) in block_ids.iter().zip(weights).enumerate() {
            sums[b] += w * basis[(i, j)];
        }
        for (s, &iw) in sums.iter_mut().zip(inv_block_w) {
            *s *= iw;
        }
        for i in 0..PROJ_M {
            let zt = basis[(i, j)] - sums[block_ids[i]];
            z_tilde[(i, j)] = zt;
            qr_buf[(i, j)] = sw[i] * zt;
        }
    }
    faer_qr_factor::qr_in_place(
        qr_buf.as_mut(),
        coeff.as_mut(),
        FPar::Seq,
        MemStack::new(mem),
        Spec::default(),
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "pre-allocated faer projector apply helper avoids heap allocations in hot loop"
)]
fn apply_faer_projector(
    block_ids: &[usize],
    weights: &[f64],
    sw: &[f64],
    inv_block_w: &[f64],
    z_tilde: FMatRef<'_, f64>,
    qr_buf: FMatRef<'_, f64>,
    coeff: FMatRef<'_, f64>,
    y: &mut FMat<f64>,
    wy: &mut FMat<f64>,
    sums: &mut [f64],
    mem: &mut MemBuffer,
) {
    let nrhs = y.ncols();
    let r = qr_buf.subrows(0, PROJ_K);
    for _ in 0..2 {
        for c in 0..nrhs {
            sums.fill(0.0);
            for (i, (&b, &w)) in block_ids.iter().zip(weights).enumerate() {
                sums[b] += w * y[(i, c)];
            }
            for (s, &iw) in sums.iter_mut().zip(inv_block_w) {
                *s *= iw;
            }
            for i in 0..PROJ_M {
                let yt = y[(i, c)] - sums[block_ids[i]];
                y[(i, c)] = yt;
                wy[(i, c)] = sw[i] * yt;
            }
        }
        faer_qr_solve::solve_lstsq_in_place(
            qr_buf,
            coeff,
            r,
            wy.as_mut(),
            FPar::Seq,
            MemStack::new(mem),
        );
        faer_matmul::matmul(
            y.as_mut(),
            Accum::Add,
            z_tilde,
            wy.as_ref().subrows(0, PROJ_K),
            -1.0,
            FPar::Seq,
        );
    }
}

struct LsIcacheState {
    qr_rhs: Col<f64>,
    beta: Col<f64>,
    basis_step: Mat<f64>,
    y_mat: Mat<f64>,
    y_vec: Vec<f64>,
    chol_buf: Mat<f64>,
    chol_rhs: Col<f64>,
    chol_sol: Col<f64>,
    trsm_left: Mat<f64>,
    trsm_right: Mat<f64>,
    vml_buf: Vec<f64>,
    ws: Workspace,
}

impl LsIcacheState {
    fn new() -> Result<Self, String> {
        let qr_bytes = SmallQr::solve_ls_workspace_bytes(QR_M, QR_P).map_err(err_s)?;
        let proj_bytes = WeightedOrthogonalProjector::build_workspace_bytes(PROJ_M, PROJ_G, PROJ_K)
            .map_err(err_s)?
            + WeightedOrthogonalProjector::mat_project_workspace_bytes(PROJ_M, PROJ_K, PROJ_NRHS)
                .map_err(err_s)?
            + WeightedOrthogonalProjector::project_workspace_bytes(PROJ_K).map_err(err_s)?;
        let ws =
            Workspace::with_capacity_bytes(qr_bytes.max(proj_bytes).max(65_536)).map_err(err_s)?;
        Ok(Self {
            qr_rhs: Col::zeros(QR_M),
            beta: Col::zeros(QR_P),
            basis_step: Mat::zeros(PROJ_M, PROJ_K),
            y_mat: Mat::zeros(PROJ_M, PROJ_NRHS),
            y_vec: vec![0.0_f64; PROJ_M],
            chol_buf: Mat::zeros(CHOL_N, CHOL_N),
            chol_rhs: Col::zeros(CHOL_N),
            chol_sol: Col::zeros(CHOL_N),
            trsm_left: Mat::zeros(TRSM_N, TRSM_K),
            trsm_right: Mat::zeros(TRSM_K, TRSM_N),
            vml_buf: vec![0.0_f64; VML_N],
            ws,
        })
    }

    fn run_loop(&mut self, fix: &IcacheFixture) -> Result<(usize, usize), String> {
        self.vml_buf.fill(0.0);
        let mut cap_after_first = 0_usize;
        let indicator = IndicatorSubspace::Partition {
            block_ids: &fix.block_ids,
            num_blocks: PROJ_G,
        };

        for step in 0..STEPS {
            let eps = 1e-9 * self.vml_buf[step];

            // (1) SmallQr least squares (44x7)
            for i in 0..QR_M {
                self.qr_rhs[i] = fix.qr_b0[i] + eps * (i as f64 + 1.0);
            }
            SmallQr::solve_ls_into_with_frame(
                fix.qr_a.as_ref(),
                self.qr_rhs.as_ref(),
                1e-12,
                self.beta.as_mut(),
                self.ws.scope(),
            )
            .map_err(err_s)?;

            // (2) WeightedOrthogonalProjectorView (m=96, g=12, k=6, nrhs=4 + 1-vec)
            for c in 0..PROJ_NRHS {
                let b_shift = 1e-4 * self.beta[c % QR_P];
                for i in 0..PROJ_M {
                    self.y_mat[(i, c)] = fix.proj_ymat0[(i, c)] + b_shift + eps;
                }
            }
            for i in 0..PROJ_M {
                self.y_vec[i] = fix.proj_yvec0[i] + 1e-4 * self.beta[i % QR_P] + eps;
            }
            if (step & 3) == 0 {
                self.basis_step
                    .as_mut()
                    .copy_from(fix.proj_basis0.as_ref())
                    .map_err(err_s)?;
                let delta = eps + 1e-6 * self.beta[0];
                for i in 0..PROJ_M {
                    self.basis_step[(i, 0)] += delta * ((i % 7) as f64 + 1.0);
                }
                let (view, mut rem) = WeightedOrthogonalProjector::build_into(
                    PROJ_M,
                    indicator,
                    Some(&fix.weights),
                    self.basis_step.as_ref(),
                    None,
                    self.ws.scope(),
                )
                .map_err(err_s)?;
                view.project_mat_in_place_with_frame(self.y_mat.as_mut(), rem.reborrow())
                    .map_err(err_s)?;
                view.project_in_place_with_frame(&mut self.y_vec, rem.reborrow())
                    .map_err(err_s)?;
            } else {
                fix.proj_ls_base
                    .project_mat_in_place_with_frame(self.y_mat.as_mut(), self.ws.scope())
                    .map_err(err_s)?;
                fix.proj_ls_base
                    .project_in_place_with_frame(&mut self.y_vec, self.ws.scope())
                    .map_err(err_s)?;
            }

            // (3) Cholesky factor_in_place + solve_with_factor_into (n=52 > CHOL_NB=48)
            self.chol_buf
                .as_mut()
                .copy_from(fix.spd0.as_ref())
                .map_err(err_s)?;
            for i in 0..CHOL_N {
                self.chol_buf[(i, i)] += 1e-4 * self.y_vec[i].abs() + eps.abs();
                self.chol_rhs[i] =
                    fix.chol_rhs0[i] + 0.05 * self.y_mat[(i, 0)] + 0.01 * self.beta[i % QR_P];
            }
            Cholesky::factor_in_place(self.chol_buf.as_mut(), Par::Seq, &mut self.ws)
                .map_err(err_s)?;
            Cholesky::solve_with_factor_into(
                self.chol_buf.as_ref(),
                self.chol_rhs.as_ref(),
                self.chol_sol.as_mut(),
            )
            .map_err(err_s)?;

            // (4) trsm_lower_left_in_place + trsm_lower_t_right_in_place (36x10 / 10x36)
            let l36 = self
                .chol_buf
                .as_ref()
                .submatrix(0, 0, TRSM_N, TRSM_N)
                .map_err(err_s)?;
            for j in 0..TRSM_K {
                for i in 0..TRSM_N {
                    self.trsm_left[(i, j)] = fix.trsm_b0[(i, j)] + 0.05 * self.chol_sol[i];
                }
            }
            blas::trsm_lower_left_in_place(l36, self.trsm_left.as_mut(), Par::Seq, &mut self.ws)
                .map_err(err_s)?;
            for j in 0..TRSM_N {
                for i in 0..TRSM_K {
                    self.trsm_right[(i, j)] = self.trsm_left[(j, i)];
                }
            }
            blas::trsm_lower_t_right_in_place(
                l36,
                self.trsm_right.as_mut(),
                Par::Seq,
                &mut self.ws,
            )
            .map_err(err_s)?;

            // (5) VML log1p_f64_in_place + exp_f64_in_place (len=96)
            for i in 0..VML_N {
                let raw = 0.05 * self.trsm_right[(i % TRSM_K, i % TRSM_N)] + 0.01 * self.y_vec[i];
                self.vml_buf[i] = raw.clamp(-0.5, 0.5);
            }
            log1p_f64_in_place(&mut self.vml_buf);
            for v in &mut self.vml_buf {
                *v *= 0.5;
            }
            exp_f64_in_place(&mut self.vml_buf);

            if step == 0 {
                cap_after_first = self.ws.capacity_bytes();
            }
        }
        Ok((cap_after_first, self.ws.capacity_bytes()))
    }
}

struct FaerIcacheState {
    qr_buf: FMat<f64>,
    qr_coeff: FMat<f64>,
    qr_rhs: FMat<f64>,
    basis_step: FMat<f64>,
    proj_zt: FMat<f64>,
    proj_qr: FMat<f64>,
    proj_coeff: FMat<f64>,
    y_mat: FMat<f64>,
    y_vec: FMat<f64>,
    wy_mat: FMat<f64>,
    wy_vec: FMat<f64>,
    sums: Vec<f64>,
    chol_buf: FMat<f64>,
    chol_sol: FMat<f64>,
    trsm_left: FMat<f64>,
    trsm_right: FMat<f64>,
    vml_buf: Vec<f64>,
    mem: MemBuffer,
}

impl FaerIcacheState {
    fn new() -> Self {
        let qr_bs = faer_qr_factor::recommended_block_size::<f64>(QR_M, QR_P);
        let proj_bs = faer_qr_factor::recommended_block_size::<f64>(PROJ_M, PROJ_K);
        let req = faer_qr_factor::qr_in_place_scratch::<f64>(
            QR_M,
            QR_P,
            qr_bs,
            FPar::Seq,
            Spec::default(),
        )
        .or(faer_qr_solve::solve_lstsq_in_place_scratch::<f64>(
            QR_M,
            QR_P,
            qr_bs,
            1,
            FPar::Seq,
        ))
        .or(faer_qr_factor::qr_in_place_scratch::<f64>(
            PROJ_M,
            PROJ_K,
            proj_bs,
            FPar::Seq,
            Spec::default(),
        ))
        .or(faer_qr_solve::solve_lstsq_in_place_scratch::<f64>(
            PROJ_M,
            PROJ_K,
            proj_bs,
            PROJ_NRHS,
            FPar::Seq,
        ))
        .or(faer_qr_solve::solve_lstsq_in_place_scratch::<f64>(
            PROJ_M,
            PROJ_K,
            proj_bs,
            1,
            FPar::Seq,
        ))
        .or(faer_llt::cholesky_in_place_scratch::<f64>(
            CHOL_N,
            FPar::Seq,
            Spec::default(),
        ))
        .or(faer_llt_solve::solve_in_place_scratch::<f64>(
            CHOL_N,
            1,
            FPar::Seq,
        ));
        Self {
            qr_buf: FMat::zeros(QR_M, QR_P),
            qr_coeff: FMat::zeros(qr_bs, QR_P),
            qr_rhs: FMat::zeros(QR_M, 1),
            basis_step: FMat::zeros(PROJ_M, PROJ_K),
            proj_zt: FMat::zeros(PROJ_M, PROJ_K),
            proj_qr: FMat::zeros(PROJ_M, PROJ_K),
            proj_coeff: FMat::zeros(proj_bs, PROJ_K),
            y_mat: FMat::zeros(PROJ_M, PROJ_NRHS),
            y_vec: FMat::zeros(PROJ_M, 1),
            wy_mat: FMat::zeros(PROJ_M, PROJ_NRHS),
            wy_vec: FMat::zeros(PROJ_M, 1),
            sums: vec![0.0_f64; PROJ_G],
            chol_buf: FMat::zeros(CHOL_N, CHOL_N),
            chol_sol: FMat::zeros(CHOL_N, 1),
            trsm_left: FMat::zeros(TRSM_N, TRSM_K),
            trsm_right: FMat::zeros(TRSM_K, TRSM_N),
            vml_buf: vec![0.0_f64; VML_N],
            mem: MemBuffer::new(req),
        }
    }

    fn run_loop(&mut self, fix: &IcacheFixture) -> Result<(), String> {
        self.vml_buf.fill(0.0);
        for step in 0..STEPS {
            let eps = 1e-9 * self.vml_buf[step];

            // (1) QR least squares (44x7)
            self.qr_buf.copy_from(&fix.qr_a_f);
            for i in 0..QR_M {
                self.qr_rhs[(i, 0)] = fix.qr_b0[i] + eps * (i as f64 + 1.0);
            }
            faer_qr_factor::qr_in_place(
                self.qr_buf.as_mut(),
                self.qr_coeff.as_mut(),
                FPar::Seq,
                MemStack::new(&mut self.mem),
                Spec::default(),
            );
            let r_qr = self.qr_buf.as_ref().subrows(0, QR_P);
            faer_qr_solve::solve_lstsq_in_place(
                self.qr_buf.as_ref(),
                self.qr_coeff.as_ref(),
                r_qr,
                self.qr_rhs.as_mut(),
                FPar::Seq,
                MemStack::new(&mut self.mem),
            );

            // (2) Weighted orthogonal projector (m=96, g=12, k=6, nrhs=4 + 1-vec)
            for c in 0..PROJ_NRHS {
                let b_shift = 1e-4 * self.qr_rhs[(c % QR_P, 0)];
                for i in 0..PROJ_M {
                    self.y_mat[(i, c)] = fix.proj_ymat0[(i, c)] + b_shift + eps;
                }
            }
            for i in 0..PROJ_M {
                self.y_vec[(i, 0)] = fix.proj_yvec0[i] + 1e-4 * self.qr_rhs[(i % QR_P, 0)] + eps;
            }
            if (step & 3) == 0 {
                let delta = eps + 1e-6 * self.qr_rhs[(0, 0)];
                for j in 0..PROJ_K {
                    for i in 0..PROJ_M {
                        let bump = if j == 0 {
                            delta * ((i % 7) as f64 + 1.0)
                        } else {
                            0.0
                        };
                        self.basis_step[(i, j)] = fix.proj_basis0[(i, j)] + bump;
                    }
                }
                factor_faer_projector(
                    &fix.block_ids,
                    &fix.weights,
                    &fix.sw,
                    &fix.inv_block_w,
                    &self.basis_step,
                    &mut self.proj_zt,
                    &mut self.proj_qr,
                    &mut self.proj_coeff,
                    &mut self.sums,
                    &mut self.mem,
                );
                apply_faer_projector(
                    &fix.block_ids,
                    &fix.weights,
                    &fix.sw,
                    &fix.inv_block_w,
                    self.proj_zt.as_ref(),
                    self.proj_qr.as_ref(),
                    self.proj_coeff.as_ref(),
                    &mut self.y_mat,
                    &mut self.wy_mat,
                    &mut self.sums,
                    &mut self.mem,
                );
                apply_faer_projector(
                    &fix.block_ids,
                    &fix.weights,
                    &fix.sw,
                    &fix.inv_block_w,
                    self.proj_zt.as_ref(),
                    self.proj_qr.as_ref(),
                    self.proj_coeff.as_ref(),
                    &mut self.y_vec,
                    &mut self.wy_vec,
                    &mut self.sums,
                    &mut self.mem,
                );
            } else {
                apply_faer_projector(
                    &fix.block_ids,
                    &fix.weights,
                    &fix.sw,
                    &fix.inv_block_w,
                    fix.proj_f_base_zt.as_ref(),
                    fix.proj_f_base_qr.as_ref(),
                    fix.proj_f_base_coeff.as_ref(),
                    &mut self.y_mat,
                    &mut self.wy_mat,
                    &mut self.sums,
                    &mut self.mem,
                );
                apply_faer_projector(
                    &fix.block_ids,
                    &fix.weights,
                    &fix.sw,
                    &fix.inv_block_w,
                    fix.proj_f_base_zt.as_ref(),
                    fix.proj_f_base_qr.as_ref(),
                    fix.proj_f_base_coeff.as_ref(),
                    &mut self.y_vec,
                    &mut self.wy_vec,
                    &mut self.sums,
                    &mut self.mem,
                );
            }

            // (3) Cholesky factor + solve (n=52)
            for j in 0..CHOL_N {
                for i in 0..CHOL_N {
                    self.chol_buf[(i, j)] = fix.spd0[(i, j)];
                }
            }
            for i in 0..CHOL_N {
                self.chol_buf[(i, i)] += 1e-4 * self.y_vec[(i, 0)].abs() + eps.abs();
                self.chol_sol[(i, 0)] = fix.chol_rhs0[i]
                    + 0.05 * self.y_mat[(i, 0)]
                    + 0.01 * self.qr_rhs[(i % QR_P, 0)];
            }
            faer_llt::cholesky_in_place(
                self.chol_buf.as_mut(),
                Default::default(),
                FPar::Seq,
                MemStack::new(&mut self.mem),
                Spec::default(),
            )
            .map_err(|e| format!("faer icache cholesky: {e:?}"))?;
            faer_llt_solve::solve_in_place(
                self.chol_buf.as_ref(),
                self.chol_sol.as_mut(),
                FPar::Seq,
                MemStack::new(&mut self.mem),
            );

            // (4) Triangular solves: L36 * X = B (36x10) and Y * L36^T = X^T (10x36)
            let l36_f = self.chol_buf.as_ref().submatrix(0, 0, TRSM_N, TRSM_N);
            for j in 0..TRSM_K {
                for i in 0..TRSM_N {
                    self.trsm_left[(i, j)] = fix.trsm_b0[(i, j)] + 0.05 * self.chol_sol[(i, 0)];
                }
            }
            solve_lower_triangular_in_place(l36_f, self.trsm_left.as_mut(), FPar::Seq);
            for j in 0..TRSM_N {
                for i in 0..TRSM_K {
                    self.trsm_right[(i, j)] = self.trsm_left[(j, i)];
                }
            }
            solve_lower_triangular_in_place(
                l36_f,
                self.trsm_right.as_mut().transpose_mut(),
                FPar::Seq,
            );

            // (5) std ln_1p + exp (len=96)
            for i in 0..VML_N {
                let raw =
                    0.05 * self.trsm_right[(i % TRSM_K, i % TRSM_N)] + 0.01 * self.y_vec[(i, 0)];
                self.vml_buf[i] = (raw.clamp(-0.5, 0.5).ln_1p() * 0.5).exp();
            }
        }
        Ok(())
    }
}

fn validate_icache(
    fix: &IcacheFixture,
    ls: &mut LsIcacheState,
    fr: &mut FaerIcacheState,
) -> Result<(usize, f64), String> {
    let (c1, ce) = ls.run_loop(fix)?;
    let (c2_1, c2_e) = ls.run_loop(fix)?;
    let ws_cap = check_ws_stable("icache_interleaved", c1, ce, c2_1, c2_e)?;
    fr.run_loop(fix)?;

    let fr_beta: Vec<f64> = (0..QR_P).map(|i| fr.qr_rhs[(i, 0)]).collect();
    let fr_yvec: Vec<f64> = (0..PROJ_M).map(|i| fr.y_vec[(i, 0)]).collect();
    let fr_chol: Vec<f64> = (0..CHOL_N).map(|i| fr.chol_sol[(i, 0)]).collect();

    let max_err = rel_vec_diff(ls.beta.as_slice(), &fr_beta)
        .max(rel_vec_diff(&ls.y_vec, &fr_yvec))
        .max(rel_frob_diff_ls_vs_faer(
            ls.y_mat.as_ref(),
            fr.y_mat.as_ref(),
        ))
        .max(rel_vec_diff(ls.chol_sol.as_slice(), &fr_chol))
        .max(rel_frob_diff_ls_vs_faer(
            ls.trsm_right.as_ref(),
            fr.trsm_right.as_ref(),
        ))
        .max(rel_vec_diff(&ls.vml_buf, &fr.vml_buf));
    if !max_err.is_finite() || max_err > PARITY_TOL {
        return Err(format!(
            "icache_interleaved parity failed: max_err={max_err:.3e} > tol={PARITY_TOL:.0e}"
        ));
    }
    Ok((ws_cap, max_err))
}

fn report_row(tsv: bool, label: &str, ls: &Timing, other: &Timing) {
    if tsv {
        println!(
            "pipelines\t10\t1\t{label}\ttrue\t{}\t{}\t{}\t{}\tfaer+std\trequired\t0.23.2\tpass\t{}\t{}\t{}\t{}",
            ls.median_ns,
            ls.min_ns,
            other.median_ns,
            other.min_ns,
            other.warmups,
            other.inner,
            ls.raw(),
            other.raw(),
        );
        return;
    }
    println!(
        "{:<58} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | faer+std",
        label,
        fmt_time(ls.median_ns),
        fmt_time(ls.min_ns),
        "",
        fmt_time(other.median_ns),
        fmt_time(other.min_ns),
        "",
        other.median_ns / ls.median_ns,
    );
}

pub(crate) fn run_embedded(tsv: bool) -> Result<(), String> {
    faer::set_global_parallelism(FPar::Seq);
    let fix = IcacheFixture::build()?;
    let mut ls = LsIcacheState::new()?;
    let mut fr = FaerIcacheState::new();
    let (ws_cap, max_err) = validate_icache(&fix, &mut ls, &mut fr)?;

    if !tsv {
        println!(
            "\n=== Issue #53 (Regime 10): Interleaved Multi-Kernel Cold-iCache Loop (16 steps, ~37 KiB data, Par::Seq) ==="
        );
        println!(
            "  Validated out-of-timer vs faer+std: max_rel_err={max_err:.2e}, shared Workspace={ws_cap} B (0 reallocs)"
        );
        println!(
            "{:<58} | {:<35} | {:<35} | {:>7} | Baseline",
            "Workload", "linearspan med (min)", "faer+std med (min)", "ref/ls"
        );
        println!("{}", "-".repeat(162));
    }

    let (t_ls, t_fr) = pair(
        2,
        10,
        2,
        || {
            ls.run_loop(black_box(&fix))?;
            black_box(&ls.vml_buf);
            Ok(())
        },
        || {
            fr.run_loop(black_box(&fix))?;
            black_box(&fr.vml_buf);
            Ok(())
        },
    )?;
    report_row(
        tsv,
        "icache_interleaved_5kernels (16 steps, ~37 KiB data)",
        &t_ls,
        &t_fr,
    );
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    if tsv {
        println!("{ICACHE_TSV_HEADER}");
    } else {
        println!("Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan.");
    }
    run_embedded(tsv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icache_interleaved_validation_and_workspace_stability() {
        let fix = IcacheFixture::build().unwrap();
        let mut ls = LsIcacheState::new().unwrap();
        let mut fr = FaerIcacheState::new();
        let (ws_cap, max_err) = validate_icache(&fix, &mut ls, &mut fr).unwrap();
        assert!(ws_cap > 0);
        assert!(max_err <= PARITY_TOL);
    }
}
