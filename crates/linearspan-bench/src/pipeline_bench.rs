//! Wave 6b pure-LA end-to-end composition pipeline benchmarks (`--bench-pipelines` /
//! `--bench-pipelines-tsv`) with out-of-timer numerical validation, workspace high-water mark
//! stability checks, Linux peak RSS (`VmHWM`) telemetry, and canonical 17-column TSV output.
//!
//! 1. `iter_gram_chol_solve`: 20 iterations (`n = 10_000, p = 32, Par::Seq`) updating smooth
//!    positive weights from $r = y - X x$, forming $G = X^\top \operatorname{diag}(w) X$ via
//!    `blas::gram_xtwx_into`, $b = X^\top (w \odot y)$, in-place `Cholesky` factor + solve.
//! 2. `woodbury_projector_loop`: 10 iterations (`n = 4_000, r = 32, B = 100, k = 10, Par::Seq`)
//!    alternating `LowRankWoodbury::solve_in_place`, `WeightedOrthogonalProjector::project_in_place`,
//!    `blas::axpy`, and `blas::dot`/`blas::scal` normalization sharing ONE `Workspace`.
//! 3. `outer_4t_mixed_solvers`: 4 OS threads (`std::thread::scope`, `Par::Seq` per thread) running
//!    a mixed sequence of `Cholesky` (`128x128`), `Lu` (`128x128`), `SymEig` (`96x96`),
//!    `LowRankWoodbury` (`n = 1000, r = 16`), and `SparseCholesky` (`30x30` 2D grid), plus
//!    Linux `/proc/self/status` `VmHWM`/`VmRSS` memory telemetry.

#![allow(
    clippy::print_stdout,
    reason = "CLI benchmark harness emits human-readable timing tables and TSV rows to stdout"
)]

use std::fmt::{Debug, Display};
use std::hint::black_box;
use std::thread;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::{factor as faer_llt, solve as faer_llt_solve};
use faer::linalg::evd::{self as faer_evd, ComputeEigenvectors};
use faer::linalg::lu::partial_pivoting::{factor as faer_lu, solve as faer_lu_solve};
use faer::linalg::matmul::triangular::{self as faer_tri, BlockStructure};
use faer::linalg::matmul::{self as faer_matmul};
use faer::linalg::solvers::Solve;
use faer::sparse::SparseColMat;
use faer::sparse::linalg::cholesky::{
    SymbolicCholesky, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::{
    Accum, Conj, Mat as FMat, MatMut as FMatMut, MatRef as FMatRef, Par as FPar, Side, Spec,
};
use linearspan::{
    Cholesky, Col, CscMat, IndicatorSubspace, LowRankWoodbury, Lu, Mat, MatRef, Par,
    SparseCholesky, SymEig, SymEigBuffer, SymbolicSparseCholesky, WeightedOrthogonalProjector,
    Workspace, blas, frobenius_norm, l2_norm, spmv_csc,
};

use crate::bench::fmt_time;
use crate::data::{
    build_grid_laplacian_2d, col_to_faer_mat, gen_col, gen_dense, gen_invertible, gen_spd,
    gen_symmetric, ls_to_faer, ortho_err, rel_vec_diff,
};
use crate::timing::{Timing, pair};

const PARITY_TOL: f64 = 1e-11;
const OWNED_PARITY_TOL: f64 = 1e-13;
const SHIFT_ALPHA: f64 = 0.05;

const PIPELINE_TSV_HEADER: &str = concat!(
    "suite\tregime\tthreads_requested\tworkload\tcomparable\tls_median_ns\tls_min_ns\t",
    "baseline_median_ns\tbaseline_min_ns\tbaseline\trole\tbaseline_version\tvalidation\t",
    "warmup_samples\tinner_iters\tls_elapsed_ns\tbaseline_elapsed_ns"
);

#[derive(Clone, Copy)]
enum PipelineBaseline {
    Faer,
    LsOwned,
    LsSerial1T,
}

impl PipelineBaseline {
    fn id(self) -> (&'static str, &'static str) {
        match self {
            Self::Faer => ("faer", "0.23.2"),
            Self::LsOwned => ("linearspan-owned", env!("CARGO_PKG_VERSION")),
            Self::LsSerial1T => ("linearspan-1t", env!("CARGO_PKG_VERSION")),
        }
    }
}

#[derive(Clone, Copy)]
struct PipelineReporter {
    tsv: bool,
    regime: u8,
    threads: usize,
}

impl PipelineReporter {
    fn new(tsv: bool, threads: usize) -> Self {
        Self {
            tsv,
            regime: 9,
            threads,
        }
    }

    fn section(self, title: &str) {
        if self.tsv {
            return;
        }
        println!("\n=== {title} ===");
        println!(
            "{:<58} | {:<35} | {:<35} | {:>7} | Baseline",
            "Workload", "linearspan med (min) GF/s", "baseline med (min) GF/s", "ref/ls"
        );
        println!("{}", "-".repeat(162));
    }

    fn row(
        self,
        label: &str,
        ls: &Timing,
        other: &Timing,
        flops: Option<f64>,
        baseline: PipelineBaseline,
    ) {
        let (base_id, base_ver) = baseline.id();
        if self.tsv {
            println!(
                "pipelines\t{}\t{}\t{label}\ttrue\t{}\t{}\t{}\t{}\t{base_id}\trequired\t{base_ver}\tpass\t{}\t{}\t{}\t{}",
                self.regime,
                self.threads,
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
        let rate = |t: &Timing| {
            flops.map_or_else(
                || "          -".to_owned(),
                |fl| format!("{:6.2} GF/s", fl / t.median_ns),
            )
        };
        println!(
            "{:<58} | {:>10} ({:>10}) {:>11} | {:>10} ({:>10}) {:>11} | {:>6.2}x | {base_id} {base_ver}",
            label,
            fmt_time(ls.median_ns),
            fmt_time(ls.min_ns),
            rate(ls),
            fmt_time(other.median_ns),
            fmt_time(other.min_ns),
            rate(other),
            other.median_ns / ls.median_ns,
        );
    }

    fn bench_pair(
        self,
        label: &str,
        (warmups, samples, inner): (usize, usize, usize),
        flops: Option<f64>,
        baseline: PipelineBaseline,
        left: impl FnMut() -> Result<(), String>,
        right: impl FnMut() -> Result<(), String>,
    ) -> Result<(Timing, Timing), String> {
        let (ls, other) = pair(warmups, samples, inner, left, right)?;
        self.row(label, &ls, &other, flops, baseline);
        Ok((ls, other))
    }
}

fn err_s(e: impl Display) -> String {
    e.to_string()
}

fn err_d(e: impl Debug) -> String {
    format!("{e:?}")
}

fn check_tol(label: &str, err: f64, tol: f64) -> Result<(), String> {
    if err.is_finite() && err <= tol {
        Ok(())
    } else {
        Err(format!("{label} exceeded tol: err={err:e} > {tol:e}"))
    }
}

fn check(label: &str, err: f64) -> Result<(), String> {
    check_tol(label, err, PARITY_TOL)
}

fn faer_col_to_vec(m: &FMat<f64>) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

fn f_gemm(c: FMatMut<'_, f64>, acc: Accum, a: FMatRef<'_, f64>, b: FMatRef<'_, f64>, alpha: f64) {
    faer_matmul::matmul(c, acc, a, b, alpha, FPar::Seq);
}

// Linux /proc/self/status Peak RSS (VmHWM / VmRSS) telemetry (100% safe Rust)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProcessMemoryKiB {
    vm_hwm_kib: u64,
    vm_rss_kib: u64,
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_status_kib(contents: &str) -> Option<ProcessMemoryKiB> {
    let mut vm_hwm_kib = None;
    let mut vm_rss_kib = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            vm_hwm_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            vm_rss_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    Some(ProcessMemoryKiB {
        vm_hwm_kib: vm_hwm_kib?,
        vm_rss_kib: vm_rss_kib?,
    })
}

fn read_process_memory_kib() -> Option<ProcessMemoryKiB> {
    #[cfg(target_os = "linux")]
    {
        parse_proc_status_kib(&std::fs::read_to_string("/proc/self/status").ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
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

// Pipeline 1: Iterative Weighted Normal-Equation Loop (iter_gram_chol_solve)

struct IterGramCholState {
    g: Mat<f64>,
    r: Vec<f64>,
    w: Vec<f64>,
    wy: Vec<f64>,
    b: Col<f64>,
    x: Col<f64>,
    ws: Workspace,
}

impl IterGramCholState {
    fn new(n: usize, p: usize) -> Self {
        Self {
            g: Mat::<f64>::zeros(p, p),
            r: vec![0.0; n],
            w: vec![0.0; n],
            wy: vec![0.0; n],
            b: Col::<f64>::zeros(p),
            x: Col::<f64>::zeros(p),
            ws: Workspace::new(),
        }
    }

    fn run_loop(
        &mut self,
        x_mat: MatRef<'_, f64>,
        y: &[f64],
        iters: usize,
    ) -> Result<(usize, usize), String> {
        self.x.as_mut_slice().fill(0.0);
        let mut cap_after_first = 0_usize;
        for iter in 0..iters {
            self.r.copy_from_slice(y);
            blas::gemv_into(1.0, &mut self.r, -1.0, x_mat, self.x.as_slice()).map_err(err_s)?;
            for (wi, &ri) in self.w.iter_mut().zip(&self.r) {
                *wi = 1.0 / (1.0 + ri * ri);
            }
            blas::hadamard_mul_into(&mut self.wy, &self.w, y).map_err(err_s)?;
            blas::gram_xtwx_into(self.g.as_mut(), x_mat, &self.w, Par::Seq, &mut self.ws)
                .map_err(err_s)?;
            blas::gemv_t_into(0.0, self.b.as_mut_slice(), 1.0, x_mat, &self.wy).map_err(err_s)?;
            Cholesky::factor_in_place(self.g.as_mut(), Par::Seq, &mut self.ws).map_err(err_s)?;
            Cholesky::solve_with_factor_into(self.g.as_ref(), self.b.as_ref(), self.x.as_mut())
                .map_err(err_s)?;
            if iter == 0 {
                cap_after_first = self.ws.capacity_bytes();
            }
        }
        Ok((cap_after_first, self.ws.capacity_bytes()))
    }
}

fn iter_gram_chol_owned(
    x_mat: MatRef<'_, f64>,
    y: &[f64],
    iters: usize,
) -> Result<Col<f64>, String> {
    let (n, p) = (x_mat.nrows(), x_mat.ncols());
    let mut x = Col::<f64>::try_zeros(p).map_err(err_s)?;
    for _ in 0..iters {
        let ax = blas::gemv(x_mat, x.as_slice()).map_err(err_s)?;
        let mut w = Vec::with_capacity(n);
        let mut wy = Vec::with_capacity(n);
        for (&yi, &axi) in y.iter().zip(ax.as_slice()) {
            let ri = yi - axi;
            let wi = 1.0 / (1.0 + ri * ri);
            w.push(wi);
            wy.push(wi * yi);
        }
        let mut g = Mat::<f64>::try_zeros(p, p).map_err(err_s)?;
        let mut iter_ws = Workspace::new();
        blas::gram_xtwx_into(g.as_mut(), x_mat, &w, Par::Seq, &mut iter_ws).map_err(err_s)?;
        let b = blas::gemv_t(x_mat, &wy).map_err(err_s)?;
        let chol = Cholesky::factor_with_par(g.as_ref(), Par::Seq).map_err(err_s)?;
        x = chol.solve(b.as_ref()).map_err(err_s)?;
    }
    Ok(x)
}

struct IterGramCholFaerState {
    wx: FMat<f64>,
    g: FMat<f64>,
    r: FMat<f64>,
    wy: FMat<f64>,
    b: FMat<f64>,
    x: FMat<f64>,
    w: Vec<f64>,
    mem: MemBuffer,
}

impl IterGramCholFaerState {
    fn new(n: usize, p: usize) -> Self {
        let req = faer_llt::cholesky_in_place_scratch::<f64>(p, FPar::Seq, Spec::default()).or(
            faer_llt_solve::solve_in_place_scratch::<f64>(p, 1, FPar::Seq),
        );
        Self {
            wx: FMat::zeros(n, p),
            g: FMat::zeros(p, p),
            r: FMat::zeros(n, 1),
            wy: FMat::zeros(n, 1),
            b: FMat::zeros(p, 1),
            x: FMat::zeros(p, 1),
            w: vec![0.0; n],
            mem: MemBuffer::new(req),
        }
    }

    fn run_loop(
        &mut self,
        x_mat: FMatRef<'_, f64>,
        y_mat: FMatRef<'_, f64>,
        iters: usize,
    ) -> Result<(), String> {
        let (n, p) = (x_mat.nrows(), x_mat.ncols());
        self.x.fill(0.0);
        for _ in 0..iters {
            self.r.copy_from(y_mat);
            f_gemm(self.r.as_mut(), Accum::Add, x_mat, self.x.as_ref(), -1.0);
            for i in 0..n {
                let ri = self.r[(i, 0)];
                let wi = 1.0 / (1.0 + ri * ri);
                self.w[i] = wi;
                self.wy[(i, 0)] = wi * y_mat[(i, 0)];
            }
            for j in 0..p {
                for i in 0..n {
                    self.wx[(i, j)] = self.w[i] * x_mat[(i, j)];
                }
            }
            faer_tri::matmul(
                &mut self.g,
                BlockStructure::TriangularLower,
                Accum::Replace,
                x_mat.transpose(),
                BlockStructure::Rectangular,
                &self.wx,
                BlockStructure::Rectangular,
                1.0,
                FPar::Seq,
            );
            f_gemm(
                self.b.as_mut(),
                Accum::Replace,
                x_mat.transpose(),
                self.wy.as_ref(),
                1.0,
            );
            let stack = MemStack::new(&mut self.mem);
            faer_llt::cholesky_in_place(
                self.g.as_mut(),
                Default::default(),
                FPar::Seq,
                stack,
                Spec::default(),
            )
            .map_err(err_d)?;
            self.x.copy_from(&self.b);
            faer_llt_solve::solve_in_place(self.g.as_ref(), self.x.as_mut(), FPar::Seq, stack);
        }
        Ok(())
    }
}

fn validate_iter_gram_chol_on(
    x_mat: MatRef<'_, f64>,
    y: &[f64],
    x_f: faer::MatRef<'_, f64>,
    y_f: faer::MatRef<'_, f64>,
    state_ls: &mut IterGramCholState,
    state_f: &mut IterGramCholFaerState,
    iters: usize,
) -> Result<usize, String> {
    let (cap_1, cap_end) = state_ls.run_loop(x_mat, y, iters)?;
    let (cap_2_first, cap_2_end) = state_ls.run_loop(x_mat, y, iters)?;
    check_ws_stable(
        "iter_gram_chol_solve",
        cap_1,
        cap_end,
        cap_2_first,
        cap_2_end,
    )?;
    let x_owned = iter_gram_chol_owned(x_mat, y, iters)?;
    state_f.run_loop(x_f, y_f, iters)?;
    let err_owned = rel_vec_diff(state_ls.x.as_slice(), x_owned.as_slice());
    if !err_owned.is_finite() || err_owned >= OWNED_PARITY_TOL {
        return Err(format!(
            "iter_gram_chol_solve shared-ws vs owned: err={err_owned:e} >= {OWNED_PARITY_TOL:e}"
        ));
    }
    check(
        "iter_gram_chol_solve shared-ws vs faer",
        rel_vec_diff(state_ls.x.as_slice(), &faer_col_to_vec(&state_f.x)),
    )?;
    Ok(cap_end)
}

fn bench_iter_gram_chol_solve(rep: PipelineReporter) -> Result<(), String> {
    const ITERS: usize = 20;
    const N: usize = 10_000;
    const P: usize = 32;

    rep.section("Pipeline 1: Iterative Weighted Normal-Equation Loop (iter_gram_chol_solve, Seq)");
    let x_mat = gen_dense(N, P, 6101);
    let y = gen_col(N, 6102);
    let x_f = ls_to_faer(x_mat.as_ref());
    let y_f = col_to_faer_mat(y.as_slice());
    let mut state_ls = IterGramCholState::new(N, P);
    let mut state_f = IterGramCholFaerState::new(N, P);
    let ws_hwm = validate_iter_gram_chol_on(
        x_mat.as_ref(),
        y.as_slice(),
        x_f.as_ref(),
        y_f.as_ref(),
        &mut state_ls,
        &mut state_f,
        ITERS,
    )?;

    let total_flops = (ITERS * (N * P * P + 4 * N * P + (P * P * P) / 3 + 2 * P * P)) as f64;
    rep.bench_pair(
        "iter_gram_chol_solve 20x (10kx32) shared-ws vs faer",
        (1, 6, 1),
        Some(total_flops),
        PipelineBaseline::Faer,
        || {
            state_ls.run_loop(x_mat.as_ref(), y.as_slice(), ITERS)?;
            black_box(&state_ls.x);
            Ok(())
        },
        || {
            state_f.run_loop(x_f.as_ref(), y_f.as_ref(), ITERS)?;
            black_box(&state_f.x);
            Ok(())
        },
    )?;
    rep.bench_pair(
        "iter_gram_chol_solve 20x (10kx32) shared-ws vs owned",
        (1, 6, 1),
        Some(total_flops),
        PipelineBaseline::LsOwned,
        || {
            state_ls.run_loop(x_mat.as_ref(), y.as_slice(), ITERS)?;
            black_box(&state_ls.x);
            Ok(())
        },
        || {
            black_box(iter_gram_chol_owned(x_mat.as_ref(), y.as_slice(), ITERS)?);
            Ok(())
        },
    )?;
    if !rep.tsv {
        println!(
            "  Shared Workspace high-water mark: {ws_hwm} bytes (stable across 20 iterations)"
        );
    }
    Ok(())
}

// Pipeline 2: Alternating Low-Rank Woodbury + Weighted Orthogonal Projector

struct FaerWoodbury {
    alpha: f64,
    inv_diag: Vec<f64>,
    w_mat: FMat<f64>,
    llt_s: faer::linalg::solvers::Llt<f64>,
}

impl FaerWoodbury {
    fn from_scaled(
        alpha: f64,
        diag: &[f64],
        v_left: FMatRef<'_, f64>,
        v_right_entry: impl Fn(usize, usize) -> f64,
    ) -> Result<Self, String> {
        let (r, n) = (v_left.nrows(), diag.len());
        let inv_diag: Vec<f64> = diag.iter().map(|&di| 1.0 / di).collect();
        let w_mat = FMat::from_fn(n, r, |i, k| inv_diag[i] * v_right_entry(i, k));
        let mut s_mat = FMat::zeros(r, r);
        f_gemm(
            s_mat.as_mut(),
            Accum::Replace,
            v_left,
            w_mat.as_ref(),
            alpha,
        );
        for k in 0..r {
            s_mat[(k, k)] += 1.0;
        }
        let llt_s = s_mat.llt(Side::Lower).map_err(err_d)?;
        Ok(Self {
            alpha,
            inv_diag,
            w_mat,
            llt_s,
        })
    }

    fn factor_low_rank_plus_diag(
        alpha: f64,
        b: FMatRef<'_, f64>,
        diag: &[f64],
    ) -> Result<Self, String> {
        Self::from_scaled(alpha, diag, b, |i, k| b[(k, i)])
    }

    fn factor_general(
        diag: &[f64],
        u: FMatRef<'_, f64>,
        m: FMatRef<'_, f64>,
    ) -> Result<Self, String> {
        let llt_m = m.llt(Side::Lower).map_err(err_d)?;
        let mut vt = FMat::zeros(u.nrows(), u.ncols());
        f_gemm(vt.as_mut(), Accum::Replace, u, llt_m.L(), 1.0);
        Self::from_scaled(1.0, diag, vt.transpose(), |i, k| vt[(i, k)])
    }

    fn solve_in_place(&self, y: &mut FMat<f64>, t: &mut FMat<f64>) {
        f_gemm(
            t.as_mut(),
            Accum::Replace,
            self.w_mat.transpose(),
            y.as_ref(),
            1.0,
        );
        self.llt_s.solve_in_place(t.as_mut());
        for (i, &inv_d) in self.inv_diag.iter().enumerate() {
            y[(i, 0)] *= inv_d;
        }
        f_gemm(
            y.as_mut(),
            Accum::Add,
            self.w_mat.as_ref(),
            t.as_ref(),
            -self.alpha,
        );
    }
}

struct FaerPartitionedProjector {
    block_ids: Vec<usize>,
    weights: Vec<f64>,
    inv_block_w: Vec<f64>,
    q_mat: FMat<f64>,
    qw_mat: FMat<f64>,
}

impl FaerPartitionedProjector {
    fn block_means(
        block_ids: &[usize],
        weights: &[f64],
        inv_w: &[f64],
        col: impl Fn(usize) -> f64,
        sums: &mut [f64],
    ) {
        sums.fill(0.0);
        for (i, (&b, &wi)) in block_ids.iter().zip(weights).enumerate() {
            sums[b] += wi * col(i);
        }
        for (s, &iw) in sums.iter_mut().zip(inv_w) {
            *s *= iw;
        }
    }

    fn build(block_ids: &[usize], num_blocks: usize, weights: &[f64], z: FMatRef<'_, f64>) -> Self {
        let (n, k) = (z.nrows(), z.ncols());
        let mut block_w = vec![0.0; num_blocks];
        for (&b, &wi) in block_ids.iter().zip(weights) {
            block_w[b] += wi;
        }
        let inv_block_w: Vec<f64> = block_w
            .into_iter()
            .map(|s| if s > 0.0 { 1.0 / s } else { 0.0 })
            .collect();
        let sw: Vec<f64> = weights.iter().map(|&wi| wi.sqrt()).collect();
        let inv_sw: Vec<f64> = sw.iter().map(|&s| 1.0 / s).collect();

        let mut wz_tilde = FMat::zeros(n, k);
        let mut sums = vec![0.0; num_blocks];
        for j in 0..k {
            Self::block_means(block_ids, weights, &inv_block_w, |i| z[(i, j)], &mut sums);
            for i in 0..n {
                wz_tilde[(i, j)] = sw[i] * (z[(i, j)] - sums[block_ids[i]]);
            }
        }
        let q_tilde = wz_tilde.qr().compute_thin_Q();
        let q_mat = FMat::from_fn(n, k, |i, j| inv_sw[i] * q_tilde[(i, j)]);
        let qw_mat = FMat::from_fn(n, k, |i, j| sw[i] * q_tilde[(i, j)]);
        Self {
            block_ids: block_ids.to_vec(),
            weights: weights.to_vec(),
            inv_block_w,
            q_mat,
            qw_mat,
        }
    }

    fn project_in_place(&self, y: &mut FMat<f64>, coeff: &mut FMat<f64>, sums: &mut [f64]) {
        let r = self.q_mat.ncols();
        for _ in 0..2 {
            Self::block_means(
                &self.block_ids,
                &self.weights,
                &self.inv_block_w,
                |i| y[(i, 0)],
                sums,
            );
            for (i, &b) in self.block_ids.iter().enumerate() {
                y[(i, 0)] -= sums[b];
            }
            f_gemm(
                coeff.as_mut().subrows_mut(0, r),
                Accum::Replace,
                self.qw_mat.transpose(),
                y.as_ref(),
                1.0,
            );
            f_gemm(
                y.as_mut(),
                Accum::Add,
                self.q_mat.as_ref(),
                coeff.as_ref().subrows(0, r),
                -1.0,
            );
        }
    }
}

struct WoodburyProjectorFixture {
    wb_ls: LowRankWoodbury,
    proj_ls: WeightedOrthogonalProjector,
    wb_f: FaerWoodbury,
    proj_f: FaerPartitionedProjector,
    v0: Vec<f64>,
    shift: Vec<f64>,
    shift_f: FMat<f64>,
}

struct FaerWoodburyProjScratch {
    v_f: FMat<f64>,
    t_wb: FMat<f64>,
    c_proj: FMat<f64>,
    block_sums: Vec<f64>,
}

impl FaerWoodburyProjScratch {
    fn new(n: usize, r: usize, b: usize, k: usize) -> Self {
        Self {
            v_f: FMat::zeros(n, 1),
            t_wb: FMat::zeros(r, 1),
            c_proj: FMat::zeros(k, 1),
            block_sums: vec![0.0; b],
        }
    }
}

impl WoodburyProjectorFixture {
    fn build(n: usize, r: usize, num_blocks: usize, k: usize) -> Result<Self, String> {
        let scale = 1.0 / (n as f64).sqrt();
        let diag: Vec<f64> = (0..n)
            .map(|i| 0.75 + 0.05 * ((i * 7) % 31) as f64)
            .collect();
        let raw_u = gen_dense(n, r, 6201);
        let u = Mat::from_fn(n, r, |i, j| raw_u[(i, j)] * scale);
        let m_spd = gen_spd(r, 6202);
        let block_ids: Vec<usize> = (0..n).map(|i| (i * 13 + 7) % num_blocks).collect();
        let weights: Vec<f64> = (0..n)
            .map(|i| 0.5 + 0.05 * ((i * 11 + 3) % 29) as f64)
            .collect();
        let z = gen_dense(n, k, 6203);

        let wb_ls =
            LowRankWoodbury::factor_general_with_par(&diag, u.as_ref(), m_spd.as_ref(), Par::Seq)
                .map_err(err_s)?;
        let proj_ls = WeightedOrthogonalProjector::build(
            n,
            IndicatorSubspace::Partition {
                block_ids: &block_ids,
                num_blocks,
            },
            Some(&weights),
            z.as_ref(),
            None,
        )
        .map_err(err_s)?;
        let wb_f = FaerWoodbury::factor_general(
            &diag,
            ls_to_faer(u.as_ref()).as_ref(),
            ls_to_faer(m_spd.as_ref()).as_ref(),
        )?;
        let proj_f = FaerPartitionedProjector::build(
            &block_ids,
            num_blocks,
            &weights,
            ls_to_faer(z.as_ref()).as_ref(),
        );

        let norm_unit = |col: Col<f64>| -> Vec<f64> {
            let nrm = l2_norm(col.as_slice());
            col.as_slice().iter().map(|&x| x / nrm).collect()
        };
        let v0 = norm_unit(gen_col(n, 6204));
        let shift = norm_unit(gen_col(n, 6205));
        let shift_f = col_to_faer_mat(&shift);

        Ok(Self {
            wb_ls,
            proj_ls,
            wb_f,
            proj_f,
            v0,
            shift,
            shift_f,
        })
    }

    fn shift_and_normalize(&self, v: &mut [f64]) -> Result<(), String> {
        blas::axpy(SHIFT_ALPHA, &self.shift, v).map_err(err_s)?;
        let sq = blas::dot(v, v).map_err(err_s)?;
        if !(sq > 0.0 && sq.is_finite()) {
            return Err(format!("non-positive/non-finite norm squared: {sq}"));
        }
        blas::scal(1.0 / sq.sqrt(), v);
        Ok(())
    }

    fn run_shared_ws(
        &self,
        v: &mut [f64],
        ws: &mut Workspace,
        iters: usize,
    ) -> Result<(usize, usize), String> {
        v.copy_from_slice(&self.v0);
        let mut cap_after_first = 0_usize;
        for iter in 0..iters {
            self.wb_ls.solve_in_place(v, ws).map_err(err_s)?;
            self.proj_ls.project_in_place(v, ws).map_err(err_s)?;
            self.shift_and_normalize(v)?;
            if iter == 0 {
                cap_after_first = ws.capacity_bytes();
            }
        }
        Ok((cap_after_first, ws.capacity_bytes()))
    }

    fn run_owned(&self, iters: usize) -> Result<Vec<f64>, String> {
        let mut v = self.v0.clone();
        for _ in 0..iters {
            let solved = self.wb_ls.solve(&v).map_err(err_s)?;
            let mut projected = self.proj_ls.project(solved.as_slice()).map_err(err_s)?;
            self.shift_and_normalize(projected.as_mut_slice())?;
            v.copy_from_slice(projected.as_slice());
        }
        Ok(v)
    }

    fn run_faer(&self, sc: &mut FaerWoodburyProjScratch, iters: usize) -> Result<(), String> {
        for (i, &val) in self.v0.iter().enumerate() {
            sc.v_f[(i, 0)] = val;
        }
        for _ in 0..iters {
            self.wb_f.solve_in_place(&mut sc.v_f, &mut sc.t_wb);
            self.proj_f
                .project_in_place(&mut sc.v_f, &mut sc.c_proj, &mut sc.block_sums);
            faer::zip!(sc.v_f.as_mut(), self.shift_f.as_ref()).for_each(|faer::unzip!(vi, si)| {
                *vi += SHIFT_ALPHA * *si;
            });
            let nrm = sc.v_f.norm_l2();
            if !(nrm > 0.0 && nrm.is_finite()) {
                return Err(format!("faer non-positive/non-finite norm: {nrm}"));
            }
            let inv_nrm = 1.0 / nrm;
            faer::zip!(sc.v_f.as_mut()).for_each(|faer::unzip!(vi)| *vi *= inv_nrm);
        }
        Ok(())
    }
}

fn validate_woodbury_projector(
    fix: &WoodburyProjectorFixture,
    v_ls: &mut [f64],
    ws: &mut Workspace,
    sc: &mut FaerWoodburyProjScratch,
    iters: usize,
) -> Result<usize, String> {
    let (cap_1, cap_end) = fix.run_shared_ws(v_ls, ws, iters)?;
    let (cap_2_first, cap_2_end) = fix.run_shared_ws(v_ls, ws, iters)?;
    check_ws_stable(
        "woodbury_projector_loop",
        cap_1,
        cap_end,
        cap_2_first,
        cap_2_end,
    )?;
    let v_owned = fix.run_owned(iters)?;
    fix.run_faer(sc, iters)?;
    check_tol(
        "woodbury_projector_loop shared-ws vs owned",
        rel_vec_diff(v_ls, &v_owned),
        OWNED_PARITY_TOL,
    )?;
    check(
        "woodbury_projector_loop shared-ws vs faer",
        rel_vec_diff(v_ls, &faer_col_to_vec(&sc.v_f)),
    )?;
    Ok(cap_end)
}

fn bench_woodbury_projector_loop(rep: PipelineReporter) -> Result<(), String> {
    const ITERS: usize = 10;
    const N: usize = 4_000;
    const R: usize = 32;
    const B: usize = 100;
    const K: usize = 10;

    rep.section("Pipeline 2: Alternating Low-Rank Woodbury + Weighted Orthogonal Projector (Seq)");
    let fix = WoodburyProjectorFixture::build(N, R, B, K)?;
    let mut v_ls = vec![0.0; N];
    let mut ws = Workspace::new();
    let mut sc = FaerWoodburyProjScratch::new(N, R, B, K);
    let ws_hwm = validate_woodbury_projector(&fix, &mut v_ls, &mut ws, &mut sc, ITERS)?;

    let total_flops = (ITERS * ((4 * N * R + 2 * R * R + N) + (8 * N * K + 3 * N) + 5 * N)) as f64;
    rep.bench_pair(
        "woodbury_projector_loop 10x (4k,r=32,B=100,k=10) vs faer",
        (2, 8, 2),
        Some(total_flops),
        PipelineBaseline::Faer,
        || {
            fix.run_shared_ws(&mut v_ls, &mut ws, ITERS)?;
            black_box(&v_ls);
            Ok(())
        },
        || {
            fix.run_faer(&mut sc, ITERS)?;
            black_box(&sc.v_f);
            Ok(())
        },
    )?;
    rep.bench_pair(
        "woodbury_projector_loop 10x (4k,r=32,B=100,k=10) vs owned",
        (2, 8, 2),
        Some(total_flops),
        PipelineBaseline::LsOwned,
        || {
            fix.run_shared_ws(&mut v_ls, &mut ws, ITERS)?;
            black_box(&v_ls);
            Ok(())
        },
        || {
            black_box(fix.run_owned(ITERS)?);
            Ok(())
        },
    )?;
    if !rep.tsv {
        println!(
            "  Shared single Workspace high-water mark: {ws_hwm} bytes (shared across Woodbury + Projector)"
        );
    }
    Ok(())
}

// Pipeline 3: Outer 4T Par::Seq Concurrent Mixed-Solver Throughput + Peak RSS

const MIX_CHOL_N: usize = 128;
const MIX_LU_N: usize = 128;
const MIX_SYMEIG_N: usize = 96;
const MIX_WB_N: usize = 1_000;
const MIX_WB_R: usize = 16;
const MIX_GRID: usize = 30;
const MIX_WB_ALPHA: f64 = 1.4;

struct DenseSystem {
    a: Mat<f64>,
    a_f: FMat<f64>,
    b: Col<f64>,
    b_f: FMat<f64>,
}

impl DenseSystem {
    fn new(a: Mat<f64>, b: Col<f64>) -> Self {
        Self {
            a_f: ls_to_faer(a.as_ref()),
            b_f: col_to_faer_mat(b.as_slice()),
            a,
            b,
        }
    }
}

struct MixedFixture {
    chol: DenseSystem,
    lu: DenseSystem,
    sym: Mat<f64>,
    sym_f: FMat<f64>,
    wb_diag: Vec<f64>,
    wb: DenseSystem,
    sp_csc: CscMat,
    sp_csc_f: SparseColMat<usize, f64>,
    sp_rhs: Col<f64>,
    sp_rhs_f: FMat<f64>,
}

impl MixedFixture {
    fn build(worker_id: usize) -> Result<Self, String> {
        let seed = 7000 + (worker_id as u64) * 100;
        let chol = DenseSystem::new(gen_spd(MIX_CHOL_N, seed + 1), gen_col(MIX_CHOL_N, seed + 2));
        let lu = DenseSystem::new(
            gen_invertible(MIX_LU_N, seed + 3),
            gen_col(MIX_LU_N, seed + 4),
        );
        let sym = gen_symmetric(MIX_SYMEIG_N, seed + 5);
        let sym_f = ls_to_faer(sym.as_ref());

        let wb_scale = 1.0 / (MIX_WB_N as f64).sqrt();
        let wb_diag: Vec<f64> = (0..MIX_WB_N)
            .map(|i| 0.8 + 0.04 * ((i * 5 + worker_id * 3) % 23) as f64)
            .collect();
        let raw_b = gen_dense(MIX_WB_R, MIX_WB_N, seed + 6);
        let wb_b = Mat::from_fn(MIX_WB_R, MIX_WB_N, |i, j| raw_b[(i, j)] * wb_scale);
        let wb = DenseSystem::new(wb_b, gen_col(MIX_WB_N, seed + 7));

        let (sp_csc, sp_csc_f) =
            build_grid_laplacian_2d(MIX_GRID, 0.02 + 0.01 * (worker_id as f64))?;
        let sp_rhs = gen_col(MIX_GRID * MIX_GRID, seed + 8);
        let sp_rhs_f = col_to_faer_mat(sp_rhs.as_slice());

        Ok(Self {
            chol,
            lu,
            sym,
            sym_f,
            wb_diag,
            wb,
            sp_csc,
            sp_csc_f,
            sp_rhs,
            sp_rhs_f,
        })
    }
}

struct LsMixedWorkerState {
    ws: Workspace,
    chol_buf: Mat<f64>,
    x_chol: Col<f64>,
    lu_buf: Mat<f64>,
    lu_perm: Vec<usize>,
    x_lu: Col<f64>,
    symeig_buf: SymEigBuffer,
    x_wb: Vec<f64>,
    sp_chol: SparseCholesky,
    x_sp: Vec<f64>,
    sp_work: Vec<f64>,
}

impl LsMixedWorkerState {
    fn new(fix: &MixedFixture) -> Result<Self, String> {
        let mut ws = Workspace::new();
        let sym = SymbolicSparseCholesky::analyze(fix.sp_csc.as_view()).map_err(err_s)?;
        let sp_chol = SparseCholesky::factor_with_symbolic(&sym, fix.sp_csc.as_view(), &mut ws)
            .map_err(err_s)?;
        let sp_n = fix.sp_csc.ncols();
        Ok(Self {
            ws,
            chol_buf: Mat::<f64>::zeros(MIX_CHOL_N, MIX_CHOL_N),
            x_chol: Col::<f64>::zeros(MIX_CHOL_N),
            lu_buf: Mat::<f64>::zeros(MIX_LU_N, MIX_LU_N),
            lu_perm: vec![0; MIX_LU_N],
            x_lu: Col::<f64>::zeros(MIX_LU_N),
            symeig_buf: SymEigBuffer::new(),
            x_wb: vec![0.0; MIX_WB_N],
            sp_chol,
            x_sp: vec![0.0; sp_n],
            sp_work: vec![0.0; sp_n],
        })
    }

    fn run_once(&mut self, fix: &MixedFixture) -> Result<(), String> {
        self.chol_buf
            .as_mut()
            .copy_from(fix.chol.a.as_ref())
            .map_err(err_s)?;
        Cholesky::factor_in_place(self.chol_buf.as_mut(), Par::Seq, &mut self.ws).map_err(err_s)?;
        Cholesky::solve_with_factor_into(
            self.chol_buf.as_ref(),
            fix.chol.b.as_ref(),
            self.x_chol.as_mut(),
        )
        .map_err(err_s)?;

        self.lu_buf
            .as_mut()
            .copy_from(fix.lu.a.as_ref())
            .map_err(err_s)?;
        Lu::factor_in_place(
            self.lu_buf.as_mut(),
            &mut self.lu_perm,
            Par::Seq,
            &mut self.ws,
        )
        .map_err(err_s)?;
        Lu::solve_with_factor_into(
            self.lu_buf.as_ref(),
            &self.lu_perm,
            fix.lu.b.as_ref(),
            self.x_lu.as_mut(),
        )
        .map_err(err_s)?;

        let eig = SymEig::factor_into(
            fix.sym.as_ref(),
            Par::Seq,
            &mut self.symeig_buf,
            &mut self.ws,
        )
        .map_err(err_s)?;
        black_box(eig.eigenvalues());

        let wb = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
            MIX_WB_ALPHA,
            fix.wb.a.as_ref(),
            &fix.wb_diag,
            Par::Seq,
        )
        .map_err(err_s)?;
        self.x_wb.copy_from_slice(fix.wb.b.as_slice());
        wb.solve_in_place(&mut self.x_wb, &mut self.ws)
            .map_err(err_s)?;

        self.sp_chol
            .refactor_into(fix.sp_csc.as_view(), &mut self.ws)
            .map_err(err_s)?;
        self.sp_chol
            .solve_into(fix.sp_rhs.as_slice(), &mut self.x_sp, &mut self.sp_work)
            .map_err(err_s)?;
        Ok(())
    }
    fn run_batch(&mut self, fix: &MixedFixture, repeats: usize) -> Result<(), String> {
        for _ in 0..repeats {
            self.run_once(fix)?;
            black_box((&self.x_chol, &self.x_lu, &self.x_wb, &self.x_sp));
        }
        Ok(())
    }
}

type LsMixedOwnedTuple = (Col<f64>, Col<f64>, SymEig, Col<f64>, Vec<f64>);

fn run_ls_mixed_owned_once(fix: &MixedFixture) -> Result<LsMixedOwnedTuple, String> {
    let x_chol = Cholesky::factor_with_par(fix.chol.a.as_ref(), Par::Seq)
        .and_then(|f| f.solve(fix.chol.b.as_ref()))
        .map_err(err_s)?;
    let x_lu = Lu::factor_with_par(fix.lu.a.as_ref(), Par::Seq)
        .and_then(|f| f.solve(fix.lu.b.as_ref()))
        .map_err(err_s)?;
    let eig = SymEig::factor_with_par(fix.sym.as_ref(), Par::Seq).map_err(err_s)?;
    let x_wb = LowRankWoodbury::factor_low_rank_plus_diag_with_par(
        MIX_WB_ALPHA,
        fix.wb.a.as_ref(),
        &fix.wb_diag,
        Par::Seq,
    )
    .and_then(|wb| wb.solve(fix.wb.b.as_slice()))
    .map_err(err_s)?;
    let x_sp = SparseCholesky::factor(&fix.sp_csc)
        .and_then(|sp| sp.solve(fix.sp_rhs.as_slice()))
        .map_err(err_s)?;
    Ok((x_chol, x_lu, eig, x_wb, x_sp))
}

struct FaerMixedWorkerState {
    mem: MemBuffer,
    chol_buf: FMat<f64>,
    x_chol: FMat<f64>,
    lu_buf: FMat<f64>,
    lu_perm_fwd: Vec<usize>,
    lu_perm_inv: Vec<usize>,
    x_lu: FMat<f64>,
    eig_s: Diag<f64>,
    eig_u: FMat<f64>,
    wb_t: FMat<f64>,
    x_wb: FMat<f64>,
    sym_sp: SymbolicCholesky<usize>,
    sp_l_vals: Vec<f64>,
    x_sp: FMat<f64>,
}

impl FaerMixedWorkerState {
    fn new(fix: &MixedFixture) -> Result<Self, String> {
        let (seq, nc, nl, ne) = (FPar::Seq, MIX_CHOL_N, MIX_LU_N, MIX_SYMEIG_N);
        let sym_sp = factorize_symbolic_cholesky(
            fix.sp_csc_f.symbolic(),
            Side::Lower,
            SymmetricOrdering::Amd,
            Default::default(),
        )
        .map_err(err_d)?;

        let req = StackReq::EMPTY
            .or(faer_llt::cholesky_in_place_scratch::<f64>(
                nc,
                seq,
                Spec::default(),
            ))
            .or(faer_llt_solve::solve_in_place_scratch::<f64>(nc, 1, seq))
            .or(faer_lu::lu_in_place_scratch::<usize, f64>(
                nl,
                nl,
                seq,
                Spec::default(),
            ))
            .or(faer_lu_solve::solve_in_place_scratch::<usize, f64>(
                nl, 1, seq,
            ))
            .or(faer_evd::self_adjoint_evd_scratch::<f64>(
                ne,
                ComputeEigenvectors::Yes,
                seq,
                Spec::default(),
            ))
            .or(sym_sp.factorize_numeric_llt_scratch::<f64>(seq, Default::default()))
            .or(sym_sp.solve_in_place_scratch::<f64>(1, seq));

        let (sp_l_len, sp_n) = (sym_sp.len_val(), fix.sp_csc_f.ncols());
        Ok(Self {
            mem: MemBuffer::new(req),
            chol_buf: FMat::zeros(nc, nc),
            x_chol: FMat::zeros(nc, 1),
            lu_buf: FMat::zeros(nl, nl),
            lu_perm_fwd: vec![0; nl],
            lu_perm_inv: vec![0; nl],
            x_lu: FMat::zeros(nl, 1),
            eig_s: Diag::zeros(ne),
            eig_u: FMat::zeros(ne, ne),
            wb_t: FMat::zeros(MIX_WB_R, 1),
            x_wb: FMat::zeros(MIX_WB_N, 1),
            sym_sp,
            sp_l_vals: vec![0.0; sp_l_len],
            x_sp: FMat::zeros(sp_n, 1),
        })
    }

    fn run_once(&mut self, fix: &MixedFixture) -> Result<(), String> {
        let seq = FPar::Seq;
        let stack = MemStack::new(&mut self.mem);

        self.chol_buf.copy_from(&fix.chol.a_f);
        faer_llt::cholesky_in_place(
            self.chol_buf.as_mut(),
            Default::default(),
            seq,
            stack,
            Spec::default(),
        )
        .map_err(err_d)?;
        self.x_chol.copy_from(&fix.chol.b_f);
        faer_llt_solve::solve_in_place(self.chol_buf.as_ref(), self.x_chol.as_mut(), seq, stack);

        self.lu_buf.copy_from(&fix.lu.a_f);
        let (_, row_perm) = faer_lu::lu_in_place(
            self.lu_buf.as_mut(),
            &mut self.lu_perm_fwd,
            &mut self.lu_perm_inv,
            seq,
            stack,
            Spec::default(),
        );
        self.x_lu.copy_from(&fix.lu.b_f);
        faer_lu_solve::solve_in_place(
            self.lu_buf.as_ref(),
            self.lu_buf.as_ref(),
            row_perm,
            self.x_lu.as_mut(),
            seq,
            stack,
        );

        faer_evd::self_adjoint_evd(
            fix.sym_f.as_ref(),
            self.eig_s.as_mut(),
            Some(self.eig_u.as_mut()),
            seq,
            stack,
            Spec::default(),
        )
        .map_err(err_d)?;

        let wb_f = FaerWoodbury::factor_low_rank_plus_diag(
            MIX_WB_ALPHA,
            fix.wb.a_f.as_ref(),
            &fix.wb_diag,
        )?;
        self.x_wb.copy_from(&fix.wb.b_f);
        wb_f.solve_in_place(&mut self.x_wb, &mut self.wb_t);

        let llt = self
            .sym_sp
            .factorize_numeric_llt(
                &mut self.sp_l_vals,
                fix.sp_csc_f.as_ref(),
                Side::Lower,
                Default::default(),
                seq,
                stack,
                Default::default(),
            )
            .map_err(err_d)?;
        self.x_sp.copy_from(&fix.sp_rhs_f);
        llt.solve_in_place_with_conj(Conj::No, self.x_sp.as_mut(), seq, stack);
        Ok(())
    }

    fn run_batch(&mut self, fix: &MixedFixture, repeats: usize) -> Result<(), String> {
        for _ in 0..repeats {
            self.run_once(fix)?;
            black_box((&self.x_chol, &self.x_lu, &self.x_wb, &self.x_sp));
        }
        Ok(())
    }
}

fn dense_linear_residual(a: MatRef<'_, f64>, x: &[f64], b: &[f64]) -> Result<f64, String> {
    let mut r = b.to_vec();
    blas::gemv_into(1.0, &mut r, -1.0, a, x).map_err(err_s)?;
    Ok(l2_norm(&r) / l2_norm(b).max(1.0))
}

fn woodbury_linear_residual(
    alpha: f64,
    b_mat: MatRef<'_, f64>,
    diag: &[f64],
    x: &[f64],
    rhs: &[f64],
) -> Result<f64, String> {
    let bx = blas::gemv(b_mat, x).map_err(err_s)?;
    let mut hx = blas::gemv_t(b_mat, bx.as_slice()).map_err(err_s)?;
    blas::scal(alpha, hx.as_mut_slice());
    let r: Vec<f64> = (0..rhs.len())
        .map(|i| rhs[i] - (diag[i] * x[i] + hx[i]))
        .collect();
    Ok(l2_norm(&r) / l2_norm(rhs).max(1.0))
}

fn sparse_linear_residual(a: &CscMat, x: &[f64], b: &[f64]) -> Result<f64, String> {
    let ax = spmv_csc(a.as_view(), x).map_err(err_s)?;
    let r: Vec<f64> = b.iter().zip(&ax).map(|(&bi, &ai)| bi - ai).collect();
    Ok(l2_norm(&r) / l2_norm(b).max(1.0))
}

fn symeig_residual(a: MatRef<'_, f64>, evals: &[f64], q: MatRef<'_, f64>) -> Result<f64, String> {
    let n = a.nrows();
    let aq = blas::gemm(a, q, Par::Seq).map_err(err_s)?;
    let mut sum_sq = 0.0_f64;
    for j in 0..n {
        let lam = evals[j];
        for i in 0..n {
            let d = aq[(i, j)] - q[(i, j)] * lam;
            sum_sq += d * d;
        }
    }
    Ok(sum_sq.sqrt() / frobenius_norm(a).map_err(err_s)?.max(1.0))
}

fn check_solve_triple(
    tag: &str,
    shared: &[f64],
    owned: &[f64],
    faer_mat: &FMat<f64>,
    mut res: impl FnMut(&[f64]) -> Result<f64, String>,
) -> Result<(), String> {
    let fv = faer_col_to_vec(faer_mat);
    check(tag, res(shared)?)?;
    check(tag, res(owned)?)?;
    check(tag, res(&fv)?)?;
    check(tag, rel_vec_diff(shared, &fv))
}

fn validate_mixed_worker(
    wid: usize,
    fix: &MixedFixture,
    ls: &mut LsMixedWorkerState,
    faer_st: &mut FaerMixedWorkerState,
) -> Result<(), String> {
    ls.run_once(fix)?;
    let (o_chol, o_lu, o_eig, o_wb, o_sp) = run_ls_mixed_owned_once(fix)?;
    faer_st.run_once(fix)?;

    let res = |tag: &str,
               s: &[f64],
               o: &[f64],
               f: &FMat<f64>,
               r: &mut dyn FnMut(&[f64]) -> Result<f64, String>| {
        check_solve_triple(tag, s, o, f, r).map_err(|e| format!("w{wid} {e}"))
    };
    res(
        "chol",
        ls.x_chol.as_slice(),
        o_chol.as_slice(),
        &faer_st.x_chol,
        &mut |x| dense_linear_residual(fix.chol.a.as_ref(), x, fix.chol.b.as_slice()),
    )?;
    res(
        "lu",
        ls.x_lu.as_slice(),
        o_lu.as_slice(),
        &faer_st.x_lu,
        &mut |x| dense_linear_residual(fix.lu.a.as_ref(), x, fix.lu.b.as_slice()),
    )?;
    res("wb", &ls.x_wb, o_wb.as_slice(), &faer_st.x_wb, &mut |x| {
        woodbury_linear_residual(
            MIX_WB_ALPHA,
            fix.wb.a.as_ref(),
            &fix.wb_diag,
            x,
            fix.wb.b.as_slice(),
        )
    })?;
    res("sp", &ls.x_sp, &o_sp, &faer_st.x_sp, &mut |x| {
        sparse_linear_residual(&fix.sp_csc, x, fix.sp_rhs.as_slice())
    })?;

    let es = SymEig::factor_into(fix.sym.as_ref(), Par::Seq, &mut ls.symeig_buf, &mut ls.ws)
        .map_err(err_s)?;
    let a = fix.sym.as_ref();
    check(
        "eig shared",
        symeig_residual(a, es.eigenvalues(), es.eigenvectors())?,
    )?;
    check("eig ortho", ortho_err(es.eigenvectors())?)?;
    check(
        "eig owned",
        symeig_residual(a, o_eig.eigenvalues(), o_eig.eigenvectors())?,
    )?;
    let mut fe: Vec<f64> = (0..MIX_SYMEIG_N).map(|i| faer_st.eig_s[i]).collect();
    fe.sort_by(f64::total_cmp);
    check("eig vs faer", rel_vec_diff(es.eigenvalues(), &fe))
}

fn run_4t_with_state<S: Send>(
    fixtures: &[MixedFixture],
    states: &mut [S],
    f: impl Fn(&MixedFixture, &mut S) -> Result<(), String> + Sync,
) -> Result<(), String> {
    thread::scope(|s| {
        let handles: Vec<_> = fixtures
            .iter()
            .zip(states.iter_mut())
            .map(|(fix, st)| {
                let f_ref = &f;
                s.spawn(move || f_ref(fix, st))
            })
            .collect();
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => return Err("4T mixed-solver worker thread panicked".to_owned()),
            }
        }
        Ok(())
    })
}

fn bench_outer_4t_mixed_solvers(tsv: bool) -> Result<(), String> {
    const WORKERS: usize = 4;
    const REPS: usize = 10;

    let rep = PipelineReporter::new(tsv, WORKERS);
    rep.section("Pipeline 3: Outer 4T Par::Seq Concurrent Mixed-Solver Throughput + Peak RSS");

    let fixtures: Vec<_> = (0..WORKERS)
        .map(MixedFixture::build)
        .collect::<Result<_, _>>()?;
    let mut ls_states: Vec<_> = fixtures
        .iter()
        .map(LsMixedWorkerState::new)
        .collect::<Result<_, _>>()?;
    let mut ls_serial_state = LsMixedWorkerState::new(&fixtures[0])?;
    let mut faer_states: Vec<_> = fixtures
        .iter()
        .map(FaerMixedWorkerState::new)
        .collect::<Result<_, _>>()?;
    let mut owned_tokens = [(); WORKERS];

    for w in 0..WORKERS {
        validate_mixed_worker(w, &fixtures[w], &mut ls_states[w], &mut faer_states[w])?;
    }

    let ls_4t_burst = |states: &mut [LsMixedWorkerState]| {
        run_4t_with_state(&fixtures, states, |fix, st| st.run_batch(fix, REPS))
    };

    let mem_before = read_process_memory_kib();
    ls_4t_burst(&mut ls_states)?;
    let mem_after_burst = read_process_memory_kib();

    rep.bench_pair(
        "outer_4t_mixed_solvers (4Tx10) shared-ws vs faer",
        (1, 6, 1),
        None,
        PipelineBaseline::Faer,
        || ls_4t_burst(&mut ls_states),
        || {
            run_4t_with_state(&fixtures, &mut faer_states, |fix, st| {
                st.run_batch(fix, REPS)
            })
        },
    )?;
    rep.bench_pair(
        "outer_4t_mixed_solvers (4Tx10) shared-ws vs owned",
        (1, 6, 1),
        None,
        PipelineBaseline::LsOwned,
        || ls_4t_burst(&mut ls_states),
        || {
            run_4t_with_state(&fixtures, &mut owned_tokens, |fix, _| {
                for _ in 0..REPS {
                    black_box(run_ls_mixed_owned_once(fix)?);
                }
                Ok(())
            })
        },
    )?;
    let (t_ls_4t_s, t_ls_1t) = rep.bench_pair(
        "outer_4t_mixed_solvers (4T vs 1T serial) shared-ws",
        (1, 6, 1),
        None,
        PipelineBaseline::LsSerial1T,
        || ls_4t_burst(&mut ls_states),
        || {
            fixtures
                .iter()
                .try_for_each(|fix| ls_serial_state.run_batch(fix, REPS))
        },
    )?;

    let mem_end = read_process_memory_kib();
    let speedup_4t = t_ls_1t.median_ns / t_ls_4t_s.median_ns;
    if !tsv {
        println!("  4T outer-parallel speedup over 1T serial: {speedup_4t:.2}x");
    }
    if let (Some(b), Some(ab), Some(ae)) = (mem_before, mem_after_burst, mem_end) {
        let burst_delta = ab.vm_hwm_kib.saturating_sub(b.vm_hwm_kib);
        let total_delta = ae.vm_hwm_kib.saturating_sub(b.vm_hwm_kib);
        if tsv {
            println!(
                "# peak_rss_kib={}\n# vm_hwm_before_4t_kib={}\n# vm_hwm_after_4t_burst_kib={}\n# vm_hwm_4t_burst_delta_kib={burst_delta}\n# vm_hwm_total_delta_kib={total_delta}\n# vm_rss_before_4t_kib={}\n# vm_rss_after_4t_kib={}",
                ae.vm_hwm_kib, b.vm_hwm_kib, ab.vm_hwm_kib, b.vm_rss_kib, ae.vm_rss_kib
            );
        } else {
            println!(
                "  Memory telemetry (Linux /proc/self/status): VmHWM before={} KiB, after_burst={} KiB (burst delta=+{} KiB), end={} KiB (total delta=+{} KiB); VmRSS before={} KiB, end={} KiB",
                b.vm_hwm_kib,
                ab.vm_hwm_kib,
                burst_delta,
                ae.vm_hwm_kib,
                total_delta,
                b.vm_rss_kib,
                ae.vm_rss_kib,
            );
        }
    }
    Ok(())
}

pub(crate) fn run(tsv: bool) -> Result<(), String> {
    faer::set_global_parallelism(FPar::Seq);
    if tsv {
        println!("{PIPELINE_TSV_HEADER}");
    } else {
        println!(
            "Reference median divided by LinearSpan median. Ratios over 1 favor LinearSpan (or 4T over 1T)."
        );
    }
    let rep_1t = PipelineReporter::new(tsv, 1);
    bench_iter_gram_chol_solve(rep_1t)?;
    bench_woodbury_projector_loop(rep_1t)?;
    bench_outer_4t_mixed_solvers(tsv)?;
    crate::icache_bench::run_embedded(tsv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_status_vm_hwm_and_rss() {
        let sample = "Name:\tlinearspan-bench\nVmPeak:\t  102400 kB\nVmHWM:\t   34560 kB\nVmRSS:\t   28120 kB\n";
        assert_eq!(
            parse_proc_status_kib(sample),
            Some(ProcessMemoryKiB {
                vm_hwm_kib: 34_560,
                vm_rss_kib: 28_120
            })
        );
        assert!(parse_proc_status_kib("Name:\tmissing\n").is_none());
    }

    #[test]
    fn pipeline_1_and_2_validation_pass_and_stabilize_workspace() {
        let (x, y) = (gen_dense(256, 12, 6101), gen_col(256, 6102));
        let (x_f, y_f) = (ls_to_faer(x.as_ref()), col_to_faer_mat(y.as_slice()));
        let (mut st_ls, mut st_f) = (
            IterGramCholState::new(256, 12),
            IterGramCholFaerState::new(256, 12),
        );
        validate_iter_gram_chol_on(
            x.as_ref(),
            y.as_slice(),
            x_f.as_ref(),
            y_f.as_ref(),
            &mut st_ls,
            &mut st_f,
            5,
        )
        .unwrap();

        let fix = WoodburyProjectorFixture::build(256, 8, 16, 4).unwrap();
        let (mut v_ls, mut ws, mut sc) = (
            vec![0.0; 256],
            Workspace::new(),
            FaerWoodburyProjScratch::new(256, 8, 16, 4),
        );
        validate_woodbury_projector(&fix, &mut v_ls, &mut ws, &mut sc, 5).unwrap();
    }

    #[test]
    fn pipeline_3_mixed_worker_validation_passes() {
        let fix = MixedFixture::build(0).unwrap();
        let (mut ls_st, mut faer_st) = (
            LsMixedWorkerState::new(&fix).unwrap(),
            FaerMixedWorkerState::new(&fix).unwrap(),
        );
        validate_mixed_worker(0, &fix, &mut ls_st, &mut faer_st).unwrap();
    }
}
