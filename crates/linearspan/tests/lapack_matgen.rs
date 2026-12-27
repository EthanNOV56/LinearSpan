//! Pure-Rust LAPACK `MATGEN` (`latms`, `latmr`, `latme`, `dlatb4`) and normalized residual /
//! orthogonality ratio harness (`dget01`–`03`, `dpot01`, `dpbt01`, `dget07`, `dqrt01`, `dqrt11`,
//! `dqrt16`, `dsyt21`, `dget51`–`52`, `dbdt01`, `dhst01`) sweeping all LinearSpan v0.1.4 dense
//! and banded solvers across SIMD/D&C boundary sizes and rectangular aspect ratios.
#![forbid(unsafe_code)]

use linearspan_blas as _;
use linearspan_core as _;
#[cfg(feature = "dense")]
use linearspan_dense as _;
#[cfg(feature = "fft")]
use linearspan_fft as _;
#[cfg(feature = "sparse")]
use linearspan_sparse as _;
#[cfg(feature = "vml")]
use linearspan_vml as _;

#[cfg(any(feature = "dense", feature = "sparse"))]
mod common {
    /// LAPACK `dlatb4` conditioning and extreme-scale constants for IEEE-754 binary64.
    pub(crate) const EPS: f64 = f64::EPSILON;
    pub(crate) const SAFMIN: f64 = f64::MIN_POSITIVE;
    pub(crate) const BADC2: f64 = 0.1 / EPS;
    pub(crate) const SMALL: f64 = 0.25 * (SAFMIN / EPS);
    pub(crate) const LARGE: f64 = 1.0 / SMALL;

    /// SIMD tail, tile, unblocked/blocked, and D&C (`128`) boundary sizes.
    pub(crate) const BOUNDARY_SIZES: &[usize] =
        &[1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 127, 128, 129];

    pub(crate) fn badc1() -> f64 {
        BADC2.sqrt()
    }

    /// Deterministic SplitMix64 PRNG (zero external dependencies).
    #[derive(Debug, Clone)]
    pub(crate) struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        pub(crate) fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        pub(crate) fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// Uniform in `(0, 1)`.
        pub(crate) fn next_open01(&mut self) -> f64 {
            let bits = self.next_u64() >> 11;
            ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
        }

        /// Uniform in `(-1, 1)`.
        pub(crate) fn next_signed(&mut self) -> f64 {
            2.0 * self.next_open01() - 1.0
        }

        /// Standard normal via Box-Muller transform.
        #[cfg(feature = "dense")]
        pub(crate) fn next_normal(&mut self) -> f64 {
            let u1 = self.next_open01();
            let u2 = self.next_open01();
            (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
        }
    }

    /// Exact power-of-two scaling `x * 2^exp` with zero mantissa rounding for `|exp| <= 2000`.
    pub(crate) fn scale_pow2(x: f64, exp: i32) -> f64 {
        if exp == 0 || x == 0.0 {
            return x;
        }
        let mut val = x;
        let mut rem = exp;
        while rem > 1000 {
            val *= 2.0_f64.powi(1000);
            rem -= 1000;
        }
        while rem < -1000 {
            val *= 2.0_f64.powi(-1000);
            rem += 1000;
        }
        val * 2.0_f64.powi(rem)
    }

    pub(crate) fn vec_one_norm(v: &[f64]) -> f64 {
        v.iter().map(|x| x.abs()).sum()
    }

    pub(crate) fn pow2_exp_for_scale(target: f64) -> i32 {
        let bits = target.abs().to_bits();
        ((bits >> 52) & 0x7ff) as i32 - 1023
    }

    pub(crate) fn rand_vec(n: usize, rng: &mut SplitMix64) -> Vec<f64> {
        (0..n).map(|_| rng.next_signed()).collect()
    }
}

#[cfg(feature = "dense")]
mod dense_matgen {
    use linearspan::blas;
    use linearspan::{
        Cholesky, Col, ColMut, ColPivQr, Complex64, EquilibratedCholesky, EquilibratedLu,
        GenSymEig, Lu, Mat, MatRef, Par, RealSchur, Result, SmallQr, SymEig, ThinSvd,
        ThinSvdBuffer, UnpivotedQr, Workspace, cholesky_packed_lower_in_place, packed_lower_len,
        real_eigenvalues, trsv_packed_lower_in_place, trsv_packed_lower_t_in_place,
    };

    use super::common::{
        BADC2, BOUNDARY_SIZES, EPS, LARGE, SMALL, SplitMix64, badc1, pow2_exp_for_scale, rand_vec,
        scale_pow2, vec_one_norm,
    };

    const ALL_MODES: &[i32] = &[0, 1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6];

    fn scale_mat_pow2(a: MatRef<'_, f64>, exp: i32) -> Mat<f64> {
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| scale_pow2(a[(i, j)], exp))
    }

    fn mat_one_norm(a: MatRef<'_, f64>) -> f64 {
        let mut max_col = 0.0_f64;
        for j in 0..a.ncols() {
            let mut sum = 0.0_f64;
            for i in 0..a.nrows() {
                sum += a[(i, j)].abs();
            }
            if sum > max_col {
                max_col = sum;
            }
        }
        max_col
    }

    /// LAPACK `dlatm1` prescribed spectrum generator supporting modes `0`, `1..6`, `-1..-6`.
    fn dlatm1(
        mode: i32,
        cond: f64,
        n: usize,
        positive_only: bool,
        rng: &mut SplitMix64,
        custom: Option<&[f64]>,
    ) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        if mode == 0 {
            return match custom {
                Some(vals) => vals[..n].to_vec(),
                None => (0..n).map(|i| 1.0 / ((i + 1) as f64)).collect(),
            };
        }
        let abs_mode = mode.abs();
        let inv_cond = 1.0 / cond;
        let mut d = vec![1.0_f64; n];
        match abs_mode {
            1 => {
                // One large (1.0), cluster of small (1/cond).
                for di in d.iter_mut().skip(1) {
                    *di = inv_cond;
                }
            }
            2 => {
                // Cluster of large (1.0), one small (1/cond).
                if n > 1 {
                    d[n - 1] = inv_cond;
                }
            }
            3 => {
                // Geometric decay: cond^(-i / (n - 1)).
                if n > 1 {
                    let denom = (n - 1) as f64;
                    for (i, di) in d.iter_mut().enumerate() {
                        *di = cond.powf(-(i as f64) / denom);
                    }
                }
            }
            4 => {
                // Arithmetic decay: 1 - (i / (n - 1)) * (1 - 1/cond).
                if n > 1 {
                    let denom = (n - 1) as f64;
                    for (i, di) in d.iter_mut().enumerate() {
                        *di = 1.0 - ((i as f64) / denom) * (1.0 - inv_cond);
                    }
                }
            }
            5 => {
                // Log-uniform random in [1/cond, 1].
                let log_inv = inv_cond.ln();
                for di in &mut d {
                    *di = (rng.next_open01() * log_inv).exp();
                }
            }
            6 => {
                // Uniform random in [1/cond, 1] (or [-1, 1] for signed spectra).
                for di in &mut d {
                    *di = if positive_only {
                        inv_cond + (1.0 - inv_cond) * rng.next_open01()
                    } else {
                        rng.next_signed()
                    };
                }
            }
            _ => unreachable!("unsupported dlatm1 mode"),
        }
        if !positive_only && abs_mode != 6 {
            for di in &mut d {
                if rng.next_u64() & 1 == 1 {
                    *di = -*di;
                }
            }
        }
        if mode < 0 {
            d.reverse();
        }
        d
    }

    fn random_householder(len: usize, rng: &mut SplitMix64) -> Option<(Vec<f64>, f64)> {
        if len <= 1 {
            return None;
        }
        let mut v = vec![0.0_f64; len];
        let mut norm2 = 0.0_f64;
        for vi in &mut v {
            let x = rng.next_normal();
            *vi = x;
            norm2 += x * x;
        }
        if norm2 == 0.0 {
            None
        } else {
            Some((v, 2.0 / norm2))
        }
    }

    fn apply_left_householder(a: &mut Mat<f64>, v: &[f64], beta: f64) {
        let m = a.nrows();
        let n = a.ncols();
        for j in 0..n {
            let mut dot = 0.0_f64;
            for (i, &vi) in v.iter().enumerate().take(m) {
                dot += vi * a[(i, j)];
            }
            let s = beta * dot;
            for (i, &vi) in v.iter().enumerate().take(m) {
                a[(i, j)] -= s * vi;
            }
        }
    }

    fn apply_right_householder(a: &mut Mat<f64>, v: &[f64], beta: f64) {
        let m = a.nrows();
        let n = a.ncols();
        for i in 0..m {
            let mut dot = 0.0_f64;
            for (j, &vj) in v.iter().enumerate().take(n) {
                dot += a[(i, j)] * vj;
            }
            let s = beta * dot;
            for (j, &vj) in v.iter().enumerate().take(n) {
                a[(i, j)] -= s * vj;
            }
        }
    }

    /// Number of random dense Householder sweeps (full for small `n`, bounded for large `n` so
    /// debug-mode tests stay fast while producing fully dense, exact-spectrum matrices).
    fn sweep_count(dim: usize) -> usize {
        if dim <= 33 { dim } else { 20 }
    }

    /// LAPACK `latms` general rectangular matrix `A = U * diag(d) * V^T`.
    fn latms_general(m: usize, n: usize, d: &[f64], rng: &mut SplitMix64) -> Mat<f64> {
        let k = m.min(n);
        let mut a = Mat::<f64>::zeros(m, n);
        for i in 0..k {
            a[(i, i)] = d[i];
        }
        let steps = sweep_count(m.max(n));
        for _ in 0..steps {
            if let Some((vl, bl)) = random_householder(m, rng) {
                apply_left_householder(&mut a, &vl, bl);
            }
            if let Some((vr, br)) = random_householder(n, rng) {
                apply_right_householder(&mut a, &vr, br);
            }
        }
        a
    }

    /// LAPACK `latms` symmetric matrix `A = U * diag(d) * U^T` (bitwise symmetric).
    fn latms_sym(n: usize, d: &[f64], rng: &mut SplitMix64) -> Mat<f64> {
        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            a[(i, i)] = d[i];
        }
        let steps = sweep_count(n);
        for _ in 0..steps {
            if let Some((v, beta)) = random_householder(n, rng) {
                apply_left_householder(&mut a, &v, beta);
                apply_right_householder(&mut a, &v, beta);
            }
        }
        // Symmetrize bitwise so inputs satisfy exact `A == A^T`.
        for j in 0..n {
            for i in (j + 1)..n {
                let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
                a[(i, j)] = avg;
                a[(j, i)] = avg;
            }
        }
        a
    }

    /// LAPACK `latmr` geometric row/column diagonal grading `D_L * A * D_R`.
    fn latmr_grade(
        a: MatRef<'_, f64>,
        row_spread: f64,
        col_spread: f64,
        symmetric: bool,
    ) -> Mat<f64> {
        let m = a.nrows();
        let n = a.ncols();
        let row_scales: Vec<f64> = (0..m)
            .map(|i| {
                if m <= 1 {
                    1.0
                } else {
                    row_spread.powf((i as f64) / ((m - 1) as f64) - 0.5)
                }
            })
            .collect();
        let col_scales: Vec<f64> = if symmetric {
            row_scales.clone()
        } else {
            (0..n)
                .map(|j| {
                    if n <= 1 {
                        1.0
                    } else {
                        col_spread.powf((j as f64) / ((n - 1) as f64) - 0.5)
                    }
                })
                .collect()
        };
        let mut out = Mat::<f64>::from_fn(m, n, |i, j| row_scales[i] * a[(i, j)] * col_scales[j]);
        if symmetric && m == n {
            for j in 0..n {
                for i in (j + 1)..n {
                    let v = out[(i, j)];
                    out[(j, i)] = v;
                }
            }
        }
        out
    }

    /// LAPACK `latme` non-normal matrix `A = X * B * X^{-1}` with prescribed real + complex-pair
    /// spectrum and eigenvector condition number `cond_x`.
    fn latme_nonnormal(n: usize, cond_x: f64, rng: &mut SplitMix64) -> Result<Mat<f64>> {
        let mut b = Mat::<f64>::zeros(n, n);
        let mut i = 0;
        while i < n {
            if i + 1 < n && (rng.next_u64() & 1 == 0) {
                let re = rng.next_signed() * 2.0;
                let im = 0.25 + rng.next_open01() * 1.5;
                b[(i, i)] = re;
                b[(i, i + 1)] = im;
                b[(i + 1, i)] = -im;
                b[(i + 1, i + 1)] = re;
                i += 2;
            } else {
                b[(i, i)] = rng.next_signed() * 2.0;
                i += 1;
            }
        }
        // Build X = U * Sigma * V^T and X^{-1} = V * Sigma^{-1} * U^T explicitly.
        let mut u = Mat::<f64>::identity(n, n);
        let mut v = Mat::<f64>::identity(n, n);
        for _ in 0..sweep_count(n) {
            if let Some((hl, bl)) = random_householder(n, rng) {
                apply_left_householder(&mut u, &hl, bl);
            }
            if let Some((hr, br)) = random_householder(n, rng) {
                apply_left_householder(&mut v, &hr, br);
            }
        }
        let sigma = dlatm1(3, cond_x, n, true, rng, None);
        let x = Mat::<f64>::from_fn(n, n, |r, c| {
            let mut acc = 0.0;
            for k in 0..n {
                acc += u[(r, k)] * sigma[k] * v[(c, k)];
            }
            acc
        });
        let x_inv = Mat::<f64>::from_fn(n, n, |r, c| {
            let mut acc = 0.0;
            for k in 0..n {
                acc += v[(r, k)] * (1.0 / sigma[k]) * u[(c, k)];
            }
            acc
        });
        let xb = blas::gemm(x.as_ref(), b.as_ref(), Par::Seq)?;
        blas::gemm(xb.as_ref(), x_inv.as_ref(), Par::Seq)
    }

    // --- LAPACK Normalized Residual & Orthogonality Ratio Checkers ---

    /// `dget01`: `||L * U - P * A||_1 / (n * ||A||_1 * eps)`.
    fn dget01(a: MatRef<'_, f64>, lu: &Lu) -> Result<f64> {
        let n = a.nrows();
        let f = lu.factors();
        let perm = lu.row_permutation();
        let l = Mat::<f64>::from_fn(n, n, |i, j| {
            if i == j {
                1.0
            } else if i > j {
                f[(i, j)]
            } else {
                0.0
            }
        });
        let u = Mat::<f64>::from_fn(n, n, |i, j| if i <= j { f[(i, j)] } else { 0.0 });
        let prod = blas::gemm(l.as_ref(), u.as_ref(), Par::Seq)?;
        let diff = Mat::<f64>::from_fn(n, n, |i, j| prod[(i, j)] - a[(perm[i], j)]);
        let norm_a = mat_one_norm(a);
        if norm_a == 0.0 {
            return Ok(mat_one_norm(diff.as_ref()));
        }
        Ok(mat_one_norm(diff.as_ref()) / ((n as f64) * norm_a * EPS))
    }

    /// `dget02`: `||b - A * x||_1 / (||A||_1 * ||x||_1 * eps)`.
    fn dget02(a: MatRef<'_, f64>, x: &[f64], b: &[f64]) -> Result<f64> {
        let ax = blas::gemv(a, x)?;
        let res: Vec<f64> = b
            .iter()
            .zip(ax.as_slice())
            .map(|(bi, axi)| bi - axi)
            .collect();
        let norm_a = mat_one_norm(a);
        let norm_x = vec_one_norm(x);
        if norm_a == 0.0 || norm_x == 0.0 {
            return Ok(vec_one_norm(&res));
        }
        Ok(vec_one_norm(&res) / (norm_a * norm_x * EPS))
    }

    /// `dget03`: `||I - A^{-1} * A||_1 / (n * ||A||_1 * ||A^{-1}||_1 * eps)`.
    fn dget03(a: MatRef<'_, f64>, a_inv: MatRef<'_, f64>) -> Result<f64> {
        let n = a.nrows();
        let prod = blas::gemm(a_inv, a, Par::Seq)?;
        let diff = Mat::<f64>::from_fn(n, n, |i, j| {
            let id = if i == j { 1.0 } else { 0.0 };
            id - prod[(i, j)]
        });
        let norm_a = mat_one_norm(a);
        let norm_inv = mat_one_norm(a_inv);
        if norm_a == 0.0 || norm_inv == 0.0 {
            return Ok(mat_one_norm(diff.as_ref()));
        }
        Ok(mat_one_norm(diff.as_ref()) / ((n as f64) * norm_a * norm_inv * EPS))
    }

    /// `dpot01`: `||L * L^T - A||_1 / (n * ||A||_1 * eps)`.
    fn dpot01(a: MatRef<'_, f64>, l: MatRef<'_, f64>) -> Result<f64> {
        let n = a.nrows();
        let llt = blas::gemm(l, l.transpose(), Par::Seq)?;
        let diff = Mat::<f64>::from_fn(n, n, |i, j| llt[(i, j)] - a[(i, j)]);
        let norm_a = mat_one_norm(a);
        if norm_a == 0.0 {
            return Ok(mat_one_norm(diff.as_ref()));
        }
        Ok(mat_one_norm(diff.as_ref()) / ((n as f64) * norm_a * EPS))
    }

    /// `dget07`: componentwise backward error `max_i |b_i - (A x)_i| / ((|A||x| + |b|)_i * eps)`.
    fn dget07(a: MatRef<'_, f64>, x: &[f64], b: &[f64]) -> f64 {
        let n = a.nrows();
        let mut worst = 0.0_f64;
        for i in 0..n {
            let mut ax_i = 0.0_f64;
            let mut abs_ax_i = 0.0_f64;
            for (j, &xj) in x.iter().enumerate() {
                let aij = a[(i, j)];
                ax_i += aij * xj;
                abs_ax_i += aij.abs() * xj.abs();
            }
            let num = (b[i] - ax_i).abs();
            let den = abs_ax_i + b[i].abs();
            if den > 0.0 {
                worst = worst.max(num / (den * EPS));
            }
        }
        worst
    }

    /// `dqrt01`: `||Q * R - A||_1 / (m * ||A||_1 * eps)`.
    fn dqrt01(a: MatRef<'_, f64>, q: MatRef<'_, f64>, r: MatRef<'_, f64>) -> Result<f64> {
        let m = a.nrows();
        let qr = blas::gemm(q, r, Par::Seq)?;
        let diff = blas::mat_sub(qr.as_ref(), a)?;
        let norm_a = mat_one_norm(a);
        if norm_a == 0.0 {
            return Ok(mat_one_norm(diff.as_ref()));
        }
        Ok(mat_one_norm(diff.as_ref()) / ((m as f64) * norm_a * EPS))
    }

    /// Gram identity for QR without inverting `R`: `||R^T R - A^T A||_1 / (m * ||A||_1^2 * eps)`.
    fn dqrt_gram(a: MatRef<'_, f64>, r: MatRef<'_, f64>) -> Result<f64> {
        let m = a.nrows();
        let rtr = blas::gemm(r.transpose(), r, Par::Seq)?;
        let ata = blas::gemm(a.transpose(), a, Par::Seq)?;
        let diff = blas::mat_sub(rtr.as_ref(), ata.as_ref())?;
        let norm_a = mat_one_norm(a);
        if norm_a == 0.0 {
            return Ok(mat_one_norm(diff.as_ref()));
        }
        Ok(mat_one_norm(diff.as_ref()) / ((m as f64) * norm_a * norm_a * EPS))
    }

    /// `dqrt11`: `||I - Q^T * Q||_1 / (m * eps)`.
    fn dqrt11(q: MatRef<'_, f64>) -> Result<f64> {
        let m = q.nrows();
        let k = q.ncols();
        let qtq = blas::gemm(q.transpose(), q, Par::Seq)?;
        let diff = Mat::<f64>::from_fn(k, k, |i, j| {
            let id = if i == j { 1.0 } else { 0.0 };
            id - qtq[(i, j)]
        });
        Ok(mat_one_norm(diff.as_ref()) / ((m as f64) * EPS))
    }

    /// `dqrt16`: normal-equation orthogonality
    /// `||A^T (b - A x)||_1 / (max(m, n) * ||A||_1 * (||b - A x||_1 + ||A||_1 * ||x||_1) * eps)`.
    fn dqrt16_normal_eq(a: MatRef<'_, f64>, x: &[f64], b: &[f64]) -> Result<f64> {
        let ax = blas::gemv(a, x)?;
        let r: Vec<f64> = b
            .iter()
            .zip(ax.as_slice())
            .map(|(bi, axi)| bi - axi)
            .collect();
        let norm_r = vec_one_norm(&r);
        let norm_a = mat_one_norm(a);
        let denom =
            (a.nrows().max(a.ncols()) as f64) * norm_a * (norm_r + norm_a * vec_one_norm(x)) * EPS;
        if denom == 0.0 {
            return Ok(0.0);
        }
        let atr = blas::gemv_t(a, &r)?;
        Ok(vec_one_norm(atr.as_slice()) / denom)
    }

    /// `dsyt21`: `(||A - Q Lambda Q^T||_1 / (n ||A||_1 eps), ||I - Q^T Q||_1 / (n eps))`.
    fn dsyt21(a: MatRef<'_, f64>, q: MatRef<'_, f64>, eigvals: &[f64]) -> Result<(f64, f64)> {
        let n = a.nrows();
        let q_lam = Mat::<f64>::from_fn(n, n, |i, j| q[(i, j)] * eigvals[j]);
        let recon = blas::gemm(q_lam.as_ref(), q.transpose(), Par::Seq)?;
        let diff = blas::mat_sub(a, recon.as_ref())?;
        let norm_a = mat_one_norm(a);
        let recon_ratio = if norm_a == 0.0 {
            mat_one_norm(diff.as_ref())
        } else {
            mat_one_norm(diff.as_ref()) / ((n as f64) * norm_a * EPS)
        };
        Ok((recon_ratio, dqrt11(q)?))
    }

    /// `dget51` / `dget52` for symmetric-definite pencil `A Q = B Q Lambda`, `Q^T B Q = I`.
    fn dget51_52(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        q: MatRef<'_, f64>,
        eigvals: &[f64],
    ) -> Result<(f64, f64)> {
        let n = a.nrows();
        let aq = blas::gemm(a, q, Par::Seq)?;
        let bq = blas::gemm(b, q, Par::Seq)?;
        let bq_lam = Mat::<f64>::from_fn(n, n, |i, j| bq[(i, j)] * eigvals[j]);
        let res = blas::mat_sub(aq.as_ref(), bq_lam.as_ref())?;
        let norm_a = mat_one_norm(a);
        let norm_b = mat_one_norm(b);
        let norm_q = mat_one_norm(q);
        let max_lam = eigvals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let denom1 = (n as f64) * (norm_a + norm_b * max_lam) * norm_q * EPS;
        let res_ratio = if denom1 == 0.0 {
            mat_one_norm(res.as_ref())
        } else {
            mat_one_norm(res.as_ref()) / denom1
        };

        let qtbq = blas::gemm(q.transpose(), bq.as_ref(), Par::Seq)?;
        let orth_diff = Mat::<f64>::from_fn(n, n, |i, j| {
            let id = if i == j { 1.0 } else { 0.0 };
            qtbq[(i, j)] - id
        });
        let denom2 = (n as f64) * norm_b * norm_q * norm_q * EPS;
        let orth_ratio = if denom2 == 0.0 {
            mat_one_norm(orth_diff.as_ref())
        } else {
            mat_one_norm(orth_diff.as_ref()) / denom2
        };
        Ok((res_ratio, orth_ratio))
    }

    /// `dbdt01`: `(||A - U Sigma V^T||_1 / (max(m,n) ||A||_1 eps), orth_U, orth_V)`.
    fn dbdt01(
        a: MatRef<'_, f64>,
        u: MatRef<'_, f64>,
        s: &[f64],
        v: MatRef<'_, f64>,
    ) -> Result<(f64, f64, f64)> {
        let m = a.nrows();
        let n = a.ncols();
        let k = s.len();
        let u_sig = Mat::<f64>::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
        let recon = blas::gemm(u_sig.as_ref(), v.transpose(), Par::Seq)?;
        let diff = blas::mat_sub(a, recon.as_ref())?;
        let norm_a = mat_one_norm(a);
        let recon_ratio = if norm_a == 0.0 {
            mat_one_norm(diff.as_ref())
        } else {
            mat_one_norm(diff.as_ref()) / ((m.max(n) as f64) * norm_a * EPS)
        };
        Ok((recon_ratio, dqrt11(u)?, dqrt11(v)?))
    }

    /// `dhst01`: `(||A - Z T Z^T||_1 / (n ||A||_1 eps), ||I - Z^T Z||_1 / (n eps))`.
    fn dhst01(a: MatRef<'_, f64>, z: MatRef<'_, f64>, t: MatRef<'_, f64>) -> Result<(f64, f64)> {
        let n = a.nrows();
        let zt = blas::gemm(z, t, Par::Seq)?;
        let recon = blas::gemm(zt.as_ref(), z.transpose(), Par::Seq)?;
        let diff = blas::mat_sub(a, recon.as_ref())?;
        let norm_a = mat_one_norm(a);
        let recon_ratio = if norm_a == 0.0 {
            mat_one_norm(diff.as_ref())
        } else {
            mat_one_norm(diff.as_ref()) / ((n as f64) * norm_a * EPS)
        };
        Ok((recon_ratio, dqrt11(z)?))
    }

    fn verify_quasi_upper_triangular(t: MatRef<'_, f64>) {
        let n = t.nrows();
        for j in 0..n {
            for i in (j + 2)..n {
                assert_eq!(
                    t[(i, j)],
                    0.0,
                    "dhst01: non-zero entry below subdiagonal ({i}, {j})"
                );
            }
        }
        for i in 1..(n.saturating_sub(1)) {
            assert!(
                !(t[(i, i - 1)] != 0.0 && t[(i + 1, i)] != 0.0),
                "dhst01: consecutive nonzero subdiagonals at row {i}"
            );
        }
    }

    fn match_complex_spectra(lhs: &[Complex64], rhs: &[Complex64], tol: f64) {
        assert_eq!(lhs.len(), rhs.len());
        let mut used = vec![false; rhs.len()];
        for &a in lhs {
            let mut best_idx = None;
            let mut best_dist = f64::INFINITY;
            for (j, &b) in rhs.iter().enumerate() {
                if !used[j] {
                    let dist = ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt();
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = Some(j);
                    }
                }
            }
            assert!(best_idx.is_some(), "unmatched eigenvalue {a}");
            if let Some(idx) = best_idx {
                assert!(
                    best_dist <= tol,
                    "spectrum mismatch: {a} vs {} (dist {best_dist:e} > {tol:e})",
                    rhs[idx]
                );
                used[idx] = true;
            }
        }
    }

    #[test]
    fn lu_and_equilibrated_lu_matgen_sweep() {
        let mut rng = SplitMix64::new(0x1a00_0001);

        // 1. Boundary sizes sweep for Lu (`dget01`, `dget02`, `dget03`).
        for &n in BOUNDARY_SIZES {
            let a = latms_general(n, n, &dlatm1(3, 1e4, n, true, &mut rng, None), &mut rng);
            let lu = Lu::factor(a.as_ref()).unwrap();
            assert!(dget01(a.as_ref(), &lu).unwrap() < 30.0);

            let b = blas::gemv(a.as_ref(), &rand_vec(n, &mut rng)).unwrap();
            let x = lu.solve(b.as_ref()).unwrap();
            assert!(dget02(a.as_ref(), x.as_slice(), b.as_slice()).unwrap() < 30.0);

            if n <= 65 {
                let inv = lu.inverse().unwrap();
                assert!(dget03(a.as_ref(), inv.as_ref()).unwrap() < 30.0);
            }
        }

        // 2. All 13 `latms` spectrum modes (`0, 1..6, -1..-6`) at n = 17.
        let custom: Vec<f64> = (0..17).map(|i| 0.1 + (i as f64) * 0.25).collect();
        for &mode in ALL_MODES {
            let d = dlatm1(mode, 1e5, 17, true, &mut rng, Some(&custom));
            let a = latms_general(17, 17, &d, &mut rng);
            let lu = Lu::factor(a.as_ref()).unwrap();
            assert!(dget01(a.as_ref(), &lu).unwrap() < 30.0);
            let b = Col::from_fn(17, |_| rng.next_signed());
            let x = lu.solve(b.as_ref()).unwrap();
            assert!(dget02(a.as_ref(), x.as_slice(), b.as_slice()).unwrap() < 30.0);
        }

        // 3. `EquilibratedLu` under `latmr` geometric grading and `dlatb4` presets.
        let base = latms_general(16, 16, &dlatm1(3, 1e3, 16, true, &mut rng, None), &mut rng);
        let graded = latmr_grade(base.as_ref(), 1e6, 1e6, false);
        let elu = EquilibratedLu::factor(graded.as_ref()).unwrap();
        let b = blas::gemv(graded.as_ref(), &rand_vec(16, &mut rng)).unwrap();
        let x = elu.solve(b.as_ref()).unwrap();
        assert!(dget02(graded.as_ref(), x.as_slice(), b.as_slice()).unwrap() < 30.0);
        assert!(dget03(graded.as_ref(), elu.inverse().unwrap().as_ref()).unwrap() < 30.0);

        for &cond in &[badc1(), BADC2] {
            let a = latms_general(16, 16, &dlatm1(3, cond, 16, true, &mut rng, None), &mut rng);
            let elu = EquilibratedLu::factor(a.as_ref()).unwrap();
            let b = Col::from_fn(16, |_| rng.next_signed());
            let x = elu.solve(b.as_ref()).unwrap();
            assert!(dget02(a.as_ref(), x.as_slice(), b.as_slice()).unwrap() < 50.0);
        }

        for &scale_target in &[SMALL, LARGE] {
            let exp = pow2_exp_for_scale(scale_target);
            let a_unit = latms_general(9, 9, &dlatm1(3, 1e2, 9, true, &mut rng, None), &mut rng);
            let a_s = scale_mat_pow2(a_unit.as_ref(), exp);
            let elu = EquilibratedLu::factor(a_s.as_ref()).unwrap();
            let b_unit = blas::gemv(a_unit.as_ref(), &rand_vec(9, &mut rng)).unwrap();
            let b_scaled = Col::from_fn(9, |i| scale_pow2(b_unit[i], exp));
            let x = elu.solve(b_scaled.as_ref()).unwrap();
            assert!(dget02(a_unit.as_ref(), x.as_slice(), b_unit.as_slice()).unwrap() < 30.0);
        }
    }

    #[test]
    fn cholesky_equilibrated_and_packed_matgen_sweep() {
        let mut rng = SplitMix64::new(0x2b00_0002);
        let mut ws = Workspace::new();

        // 1. Boundary sizes sweep for Cholesky (`dpot01`, `dget02`, `dget03`).
        for &n in BOUNDARY_SIZES {
            let a = latms_sym(n, &dlatm1(3, 1e4, n, true, &mut rng, None), &mut rng);
            let chol = Cholesky::factor(a.as_ref()).unwrap();
            assert!(dpot01(a.as_ref(), chol.lower_factor()).unwrap() < 30.0);

            let b = blas::gemv(a.as_ref(), &rand_vec(n, &mut rng)).unwrap();
            let x = chol.solve(b.as_ref()).unwrap();
            assert!(dget02(a.as_ref(), x.as_slice(), b.as_slice()).unwrap() < 30.0);

            if n <= 65 {
                assert!(dget03(a.as_ref(), chol.inverse().unwrap().as_ref()).unwrap() < 30.0);
            }
        }

        // 2. All 13 `latms` modes for SPD Cholesky + `solve_refined_into` (`dget07`).
        let custom: Vec<f64> = (0..17).map(|i| 0.25 + (i as f64) * 0.5).collect();
        for &mode in ALL_MODES {
            let d = dlatm1(mode, badc1(), 17, true, &mut rng, Some(&custom));
            let a = latms_sym(17, &d, &mut rng);
            let chol = Cholesky::factor(a.as_ref()).unwrap();
            assert!(dpot01(a.as_ref(), chol.lower_factor()).unwrap() < 30.0);

            let b = blas::gemv(a.as_ref(), &rand_vec(17, &mut rng)).unwrap();
            let mut x_ref = vec![0.0_f64; 17];
            chol.solve_refined_into(
                a.as_ref(),
                b.as_ref(),
                ColMut::from_slice_mut(&mut x_ref),
                &mut ws,
            )
            .unwrap();
            assert!(dget07(a.as_ref(), &x_ref, b.as_slice()) < 30.0);
        }

        // 3. `EquilibratedCholesky` with `latmr` symmetric grading & `dlatb4` SMALL/LARGE.
        let base = latms_sym(16, &dlatm1(3, 1e3, 16, true, &mut rng, None), &mut rng);
        let graded = latmr_grade(base.as_ref(), 1e6, 1e6, true);
        let echol = EquilibratedCholesky::factor(graded.as_ref()).unwrap();
        assert!(dpot01(graded.as_ref(), echol.lower_factor().unwrap().as_ref()).unwrap() < 30.0);
        let b = blas::gemv(graded.as_ref(), &rand_vec(16, &mut rng)).unwrap();
        let x = echol.solve(b.as_ref()).unwrap();
        assert!(dget02(graded.as_ref(), x.as_slice(), b.as_slice()).unwrap() < 30.0);
        assert!(dget03(graded.as_ref(), echol.inverse().unwrap().as_ref()).unwrap() < 30.0);

        for &scale_target in &[SMALL, LARGE] {
            let exp = pow2_exp_for_scale(scale_target) & !1;
            let a_unit = latms_sym(9, &dlatm1(3, 1e2, 9, true, &mut rng, None), &mut rng);
            let a_s = scale_mat_pow2(a_unit.as_ref(), exp);
            let echol = EquilibratedCholesky::factor(a_s.as_ref()).unwrap();
            let l_unit = scale_mat_pow2(echol.lower_factor().unwrap().as_ref(), -(exp / 2));
            assert!(dpot01(a_unit.as_ref(), l_unit.as_ref()).unwrap() < 30.0);

            let b_unit = blas::gemv(a_unit.as_ref(), &rand_vec(9, &mut rng)).unwrap();
            let b_scaled = Col::from_fn(9, |i| scale_pow2(b_unit[i], exp));
            let x = echol.solve(b_scaled.as_ref()).unwrap();
            assert!(dget02(a_unit.as_ref(), x.as_slice(), b_unit.as_slice()).unwrap() < 30.0);
        }

        // 4. Packed lower Cholesky + trsv_packed_lower[_t]_in_place across SIMD boundaries.
        for &n in &[1_usize, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65] {
            let a = latms_sym(n, &dlatm1(3, 1e4, n, true, &mut rng, None), &mut rng);
            let mut packed = Vec::with_capacity(packed_lower_len(n).unwrap());
            for i in 0..n {
                for j in 0..=i {
                    packed.push(a[(i, j)]);
                }
            }
            cholesky_packed_lower_in_place(n, &mut packed).unwrap();
            let l = Mat::<f64>::from_fn(n, n, |i, j| {
                if i >= j {
                    packed[i * (i + 1) / 2 + j]
                } else {
                    0.0
                }
            });
            assert!(dpot01(a.as_ref(), l.as_ref()).unwrap() < 30.0);

            let b = blas::gemv(a.as_ref(), &rand_vec(n, &mut rng)).unwrap();
            let mut x = b.as_slice().to_vec();
            trsv_packed_lower_in_place(n, &packed, &mut x).unwrap();
            trsv_packed_lower_t_in_place(n, &packed, &mut x).unwrap();
            assert!(dget02(a.as_ref(), &x, b.as_slice()).unwrap() < 30.0);
        }
    }

    #[test]
    fn qr_family_matgen_sweep() {
        let mut rng = SplitMix64::new(0x3c00_0003);
        let mut ws = Workspace::new();

        // 1. UnpivotedQr across square boundary sizes and tall/wide rectangular shapes.
        let rect_shapes = [
            (17, 7),
            (7, 17),
            (33, 16),
            (16, 33),
            (65, 17),
            (17, 65),
            (129, 33),
            (33, 129),
        ];
        for &(m, n) in BOUNDARY_SIZES
            .iter()
            .map(|&s| (s, s))
            .collect::<Vec<_>>()
            .iter()
            .chain(rect_shapes.iter())
        {
            let k = m.min(n);
            let d = dlatm1(3, 1e4, k, true, &mut rng, None);
            let a = latms_general(m, n, &d, &mut rng);
            let uqr = UnpivotedQr::factor(a.as_ref()).unwrap();
            let q = uqr.q_cols(0..k).unwrap();
            let r01 = dqrt01(a.as_ref(), q.as_ref(), uqr.r_factor()).unwrap();
            let r11 = dqrt11(q.as_ref()).unwrap();
            assert!(r01 < 30.0, "UnpivotedQr dqrt01 failed at {m}x{n}: {r01:.3}");
            assert!(r11 < 30.0, "UnpivotedQr dqrt11 failed at {m}x{n}: {r11:.3}");

            // Verify implicit Q^T * A recovers R (with zeros below row k) and Q * (Q^T * A) = A.
            let mut work = a.clone();
            uqr.apply_q_transpose_left_in_place(work.as_mut(), &mut ws)
                .unwrap();
            let norm_a = mat_one_norm(a.as_ref()).max(1.0);
            for i in 0..m {
                for j in 0..n {
                    let expected = if i < k { uqr.r_factor()[(i, j)] } else { 0.0 };
                    assert!((work[(i, j)] - expected).abs() <= 30.0 * (m as f64) * norm_a * EPS);
                }
            }
            uqr.apply_q_left_in_place(work.as_mut(), &mut ws).unwrap();
            let diff = blas::mat_sub(work.as_ref(), a.as_ref()).unwrap();
            assert!(
                mat_one_norm(diff.as_ref()) / ((m as f64) * norm_a * EPS) < 30.0,
                "UnpivotedQr Q*(Q^T*A) round-trip failed at {m}x{n}"
            );
        }

        // 2. ColPivQr across boundary sizes, rectangular shapes, all 13 modes, and latmr/dlatb4.
        let custom: Vec<f64> = (0..13).map(|i| 0.5 + (i as f64) * 0.3).collect();
        for &mode in ALL_MODES {
            let d = dlatm1(mode, 1e5, 13, true, &mut rng, Some(&custom));
            let a = latms_general(21, 13, &d, &mut rng);
            let qr = ColPivQr::factor(a.as_ref()).unwrap();
            assert_eq!(qr.rank(), 13);

            // Exact Gram identity `R^T R == (A Pi)^T (A Pi)` without amplifying by cond(R),
            // plus `dqrt01` on `Q = (A Pi) R^{-1}` and overdetermined `dqrt16`.
            let perm = qr.pivot_order();
            let a_perm = Mat::<f64>::from_fn(21, 13, |i, j| a[(i, perm[j])]);
            assert!(dqrt_gram(a_perm.as_ref(), qr.r_factor()).unwrap() < 30.0);
            let mut q = a_perm.clone();
            blas::trsm_upper_right_in_place(qr.r_factor(), q.as_mut(), Par::Seq, &mut ws).unwrap();
            assert!(dqrt01(a_perm.as_ref(), q.as_ref(), qr.r_factor()).unwrap() < 30.0);

            let b = Col::from_fn(21, |_| rng.next_signed());
            let x = qr.solve_ls(b.as_ref()).unwrap();
            let r16 = dqrt16_normal_eq(a.as_ref(), x.as_slice(), b.as_slice()).unwrap();
            assert!(r16 < 50.0, "ColPivQr mode={mode} dqrt16 ratio={r16:.3}");
        }

        // Well-conditioned explicit `Q = (A Pi) R^{-1}` orthogonality check (`dqrt11 < 30`).
        let a_well = latms_general(21, 13, &dlatm1(3, 10.0, 13, true, &mut rng, None), &mut rng);
        let qr_well = ColPivQr::factor(a_well.as_ref()).unwrap();
        let perm_w = qr_well.pivot_order();
        let a_perm_w = Mat::<f64>::from_fn(21, 13, |i, j| a_well[(i, perm_w[j])]);
        let mut q_well = a_perm_w.clone();
        blas::trsm_upper_right_in_place(qr_well.r_factor(), q_well.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        assert!(dqrt01(a_perm_w.as_ref(), q_well.as_ref(), qr_well.r_factor()).unwrap() < 30.0);
        assert!(dqrt11(q_well.as_ref()).unwrap() < 30.0);

        for &(m, n) in &[
            (1, 1),
            (7, 7),
            (16, 16),
            (33, 33),
            (65, 65),
            (128, 128),
            (129, 129),
            (65, 17),
            (17, 65),
        ] {
            let k = m.min(n);
            let d = dlatm1(3, 1e4, k, true, &mut rng, None);
            let a = latms_general(m, n, &d, &mut rng);
            let qr = ColPivQr::factor(a.as_ref()).unwrap();
            assert_eq!(qr.rank(), k);
            let x_true: Vec<f64> = (0..n).map(|_| rng.next_signed()).collect();
            let b = blas::gemv(a.as_ref(), &x_true).unwrap();
            let x = qr.solve_ls(b.as_ref()).unwrap();
            let r02 = dget02(a.as_ref(), x.as_slice(), b.as_slice()).unwrap();
            assert!(
                r02 < 50.0,
                "ColPivQr consistent dget02 at {m}x{n}: {r02:.3}"
            );
        }

        // `ColPivQr::factor_equilibrated` with `latmr` 1e10 column grading & `dlatb4` presets.
        let d_eq = dlatm1(3, 10.0, 12, true, &mut rng, None);
        let a_eq = latmr_grade(
            latms_general(25, 12, &d_eq, &mut rng).as_ref(),
            1.0,
            1e10,
            false,
        );
        let qr_eq = ColPivQr::factor_equilibrated(a_eq.as_ref()).unwrap();
        assert_eq!(qr_eq.rank(), 12);
        let exps = qr_eq.col_scale_exponents();
        let perm = qr_eq.pivot_order();
        let a_scaled_perm = Mat::<f64>::from_fn(25, 12, |i, j| {
            scale_pow2(a_eq[(i, perm[j])], -exps[perm[j]])
        });
        assert!(dqrt_gram(a_scaled_perm.as_ref(), qr_eq.r_factor()).unwrap() < 30.0);
        let mut q_eq = a_scaled_perm.clone();
        blas::trsm_upper_right_in_place(qr_eq.r_factor(), q_eq.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        assert!(dqrt01(a_scaled_perm.as_ref(), q_eq.as_ref(), qr_eq.r_factor()).unwrap() < 30.0);
        assert!(dqrt11(q_eq.as_ref()).unwrap() < 30.0);

        for &(label, scale_target) in &[("SMALL", SMALL), ("LARGE", LARGE)] {
            let exp = pow2_exp_for_scale(scale_target);
            let d = dlatm1(3, 1e2, 8, true, &mut rng, None);
            let a_unit = latms_general(15, 8, &d, &mut rng);
            let a_scaled = scale_mat_pow2(a_unit.as_ref(), exp);
            let qr = ColPivQr::factor_equilibrated(a_scaled.as_ref()).unwrap();
            assert_eq!(qr.rank(), 8);
            let x_true: Vec<f64> = (0..8).map(|_| rng.next_signed()).collect();
            let b_unit = blas::gemv(a_unit.as_ref(), &x_true).unwrap();
            let b_scaled = Col::from_fn(15, |i| scale_pow2(b_unit[i], exp));
            let x = qr.solve_ls(b_scaled.as_ref()).unwrap();
            let r02 = dget02(a_unit.as_ref(), x.as_slice(), b_unit.as_slice()).unwrap();
            assert!(r02 < 30.0, "ColPivQr {label} dget02 ratio={r02:.3}");
        }

        // 3. SmallQr across tall/square boundary shapes (consistent dget02, overdetermined dqrt16,
        //    and multi-RHS solve_ls_mat_into).
        for &(m, p) in &[(1, 1), (7, 3), (8, 8), (17, 9), (33, 16), (65, 17)] {
            let d = dlatm1(3, 1e4, p, true, &mut rng, None);
            let a = latms_general(m, p, &d, &mut rng);
            let sqr = SmallQr::factor(a.as_ref(), 1e-12).unwrap();
            assert_eq!(sqr.r_factor().shape(), (p, p));
            for i in 0..p {
                assert!(sqr.r_factor()[(i, i)].is_finite() && sqr.r_factor()[(i, i)] != 0.0);
            }

            let x_true: Vec<f64> = (0..p).map(|_| rng.next_signed()).collect();
            let b_cons = blas::gemv(a.as_ref(), &x_true).unwrap();
            let x_cons = sqr.solve_ls(b_cons.as_ref()).unwrap();
            let r02 = dget02(a.as_ref(), x_cons.as_slice(), b_cons.as_slice()).unwrap();
            assert!(r02 < 30.0, "SmallQr consistent dget02 at {m}x{p}: {r02:.3}");

            let b_over = Col::from_fn(m, |_| rng.next_signed());
            let x_over = sqr.solve_ls(b_over.as_ref()).unwrap();
            let r16 = dqrt16_normal_eq(a.as_ref(), x_over.as_slice(), b_over.as_slice()).unwrap();
            assert!(r16 < 50.0, "SmallQr dqrt16 failed at {m}x{p}: {r16:.3}");

            let b_mat =
                Mat::<f64>::from_fn(m, 2, |i, c| if c == 0 { b_cons[i] } else { b_over[i] });
            let mut x_mat = Mat::<f64>::zeros(p, 2);
            SmallQr::solve_ls_mat_into(a.as_ref(), b_mat.as_ref(), 1e-12, x_mat.as_mut(), &mut ws)
                .unwrap();
            for j in 0..p {
                assert!((x_mat[(j, 0)] - x_cons[j]).abs() <= 1e-11);
                assert!((x_mat[(j, 1)] - x_over[j]).abs() <= 1e-11);
            }
        }
    }

    #[test]
    fn thin_svd_matgen_sweep() {
        let mut rng = SplitMix64::new(0x4d00_0004);
        let mut ws = Workspace::new();
        let mut buf = ThinSvdBuffer::new();

        // 1. Boundary square sizes (crossing `< 128` QR and `>= 128` D&C) + tall/wide aspect ratios
        //    covering both `< 1.6` and `>= 1.6` QR pre-reduction.
        let shapes: Vec<(usize, usize)> = BOUNDARY_SIZES
            .iter()
            .map(|&n| (n, n))
            .chain([
                (17, 15),
                (15, 17),
                (33, 16),
                (16, 33),
                (65, 17),
                (17, 65),
                (129, 32),
                (32, 129),
            ])
            .collect();

        for (m, n) in shapes {
            let k = m.min(n);
            let d = dlatm1(3, 1e4, k, true, &mut rng, None);
            let a = latms_general(m, n, &d, &mut rng);
            let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
            let s = svd.singular_values();
            assert_eq!(s.len(), k);
            for w in s.windows(2) {
                assert!(
                    w[0] >= w[1] && w[1] >= 0.0,
                    "singular values not non-increasing"
                );
            }
            let (r_rec, r_u, r_v) = dbdt01(a.as_ref(), svd.u(), s, svd.v()).unwrap();
            assert!(r_rec < 40.0, "ThinSvd dbdt01 recon at {m}x{n}: {r_rec:.3}");
            assert!(r_u < 40.0, "ThinSvd dbdt01 orth_U at {m}x{n}: {r_u:.3}");
            assert!(r_v < 40.0, "ThinSvd dbdt01 orth_V at {m}x{n}: {r_v:.3}");
        }

        // 2. All 13 `latms` modes on rectangular 17x13 + `solve_ls_refined_into` & `pinv`.
        let custom: Vec<f64> = (0..13).map(|i| 0.2 + (i as f64) * 0.4).collect();
        for &mode in ALL_MODES {
            let d = dlatm1(mode, badc1(), 13, true, &mut rng, Some(&custom));
            let a = latms_general(17, 13, &d, &mut rng);
            let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
            let (r_rec, r_u, r_v) =
                dbdt01(a.as_ref(), svd.u(), svd.singular_values(), svd.v()).unwrap();
            assert!(r_rec < 40.0, "ThinSvd mode={mode} recon={r_rec:.3}");
            assert!(r_u < 40.0, "ThinSvd mode={mode} orth_U={r_u:.3}");
            assert!(r_v < 40.0, "ThinSvd mode={mode} orth_V={r_v:.3}");
        }

        // `solve_ls_refined_into` and `pinv` verification.
        let d_ls = dlatm1(3, badc1(), 12, true, &mut rng, None);
        let a_ls = latms_general(24, 12, &d_ls, &mut rng);
        let x_true = Mat::<f64>::from_fn(12, 2, |_, _| rng.next_signed());
        let b_ls = blas::gemm(a_ls.as_ref(), x_true.as_ref(), Par::Seq).unwrap();
        let mut x_out = Mat::<f64>::zeros(12, 2);
        ThinSvd::solve_ls_refined_into(
            a_ls.as_ref(),
            b_ls.as_ref(),
            None,
            x_out.as_mut(),
            Par::Seq,
            &mut buf,
            &mut ws,
        )
        .unwrap();
        for c in 0..2 {
            let x_col: Vec<f64> = (0..12).map(|i| x_out[(i, c)]).collect();
            let b_col: Vec<f64> = (0..24).map(|i| b_ls[(i, c)]).collect();
            let r02 = dget02(a_ls.as_ref(), &x_col, &b_col).unwrap();
            assert!(
                r02 < 50.0,
                "ThinSvd solve_ls_refined_into dget02 ratio={r02:.3}"
            );
        }
        let svd_ls = ThinSvd::factor_thin(a_ls.as_ref()).unwrap();
        let pinv = svd_ls.pinv(None).unwrap();
        let pinv_a = blas::gemm(pinv.as_ref(), a_ls.as_ref(), Par::Seq).unwrap();
        let eye = Mat::<f64>::identity(12, 12);
        let diff = blas::mat_sub(pinv_a.as_ref(), eye.as_ref()).unwrap();
        assert!(
            mat_one_norm(diff.as_ref())
                / (12.0 * mat_one_norm(a_ls.as_ref()) * mat_one_norm(pinv.as_ref()) * EPS)
                < 50.0
        );

        // 3. `dlatb4` BADC2, SMALL, LARGE extreme scale presets.
        let d_bad2 = dlatm1(3, BADC2, 16, true, &mut rng, None);
        let a_bad2 = latms_general(16, 16, &d_bad2, &mut rng);
        let svd_bad2 = ThinSvd::factor_thin(a_bad2.as_ref()).unwrap();
        let (r_rec, r_u, r_v) = dbdt01(
            a_bad2.as_ref(),
            svd_bad2.u(),
            svd_bad2.singular_values(),
            svd_bad2.v(),
        )
        .unwrap();
        assert!(r_rec < 50.0 && r_u < 50.0 && r_v < 50.0);

        for &(label, scale_target) in &[("SMALL", SMALL), ("LARGE", LARGE)] {
            let exp = pow2_exp_for_scale(scale_target);
            let d = dlatm1(3, 1e3, 12, true, &mut rng, None);
            let a_unit = latms_general(17, 12, &d, &mut rng);
            let a_scaled = scale_mat_pow2(a_unit.as_ref(), exp);
            let svd = ThinSvd::factor_thin(a_scaled.as_ref()).unwrap();
            let s_unit: Vec<f64> = svd
                .singular_values()
                .iter()
                .map(|&v| scale_pow2(v, -exp))
                .collect();
            let (r_rec, r_u, r_v) = dbdt01(a_unit.as_ref(), svd.u(), &s_unit, svd.v()).unwrap();
            assert!(
                r_rec < 40.0 && r_u < 40.0 && r_v < 40.0,
                "ThinSvd {label} failed: rec={r_rec:.3} u={r_u:.3} v={r_v:.3}"
            );
        }
    }

    #[test]
    fn symeig_and_gensymeig_matgen_sweep() {
        let mut rng = SplitMix64::new(0x5e00_0005);

        // 1. SymEig across all SIMD/D&C boundary sizes (including 127, 128, 129).
        for &n in BOUNDARY_SIZES {
            let d = dlatm1(3, 1e4, n, false, &mut rng, None);
            let a = latms_sym(n, &d, &mut rng);
            let eig = SymEig::factor(a.as_ref()).unwrap();
            let vals = eig.eigenvalues();
            assert_eq!(vals.len(), n);
            for w in vals.windows(2) {
                assert!(
                    w[0] <= w[1],
                    "SymEig eigenvalues not non-decreasing at n={n}"
                );
            }
            let (r_rec, r_orth) = dsyt21(a.as_ref(), eig.eigenvectors(), vals).unwrap();
            assert!(r_rec < 40.0, "SymEig dsyt21 recon at n={n}: {r_rec:.3}");
            assert!(r_orth < 40.0, "SymEig dsyt21 orth at n={n}: {r_orth:.3}");
        }

        // 2. All 13 `latms` modes (both signed indefinite and SPD) + `dlatb4` presets.
        let custom: Vec<f64> = (0..17).map(|i| (i as f64) - 8.0).collect();
        for &mode in ALL_MODES {
            for &positive_only in &[false, true] {
                let d = dlatm1(mode, badc1(), 17, positive_only, &mut rng, Some(&custom));
                let a = latms_sym(17, &d, &mut rng);
                let eig = SymEig::factor(a.as_ref()).unwrap();
                let (r_rec, r_orth) =
                    dsyt21(a.as_ref(), eig.eigenvectors(), eig.eigenvalues()).unwrap();
                assert!(
                    r_rec < 40.0 && r_orth < 40.0,
                    "SymEig mode={mode} pos={positive_only}: rec={r_rec:.3} orth={r_orth:.3}"
                );
            }
        }

        let d_bad2 = dlatm1(3, BADC2, 16, false, &mut rng, None);
        let a_bad2 = latms_sym(16, &d_bad2, &mut rng);
        let eig_bad2 = SymEig::factor(a_bad2.as_ref()).unwrap();
        let (r_rec, r_orth) = dsyt21(
            a_bad2.as_ref(),
            eig_bad2.eigenvectors(),
            eig_bad2.eigenvalues(),
        )
        .unwrap();
        assert!(r_rec < 40.0 && r_orth < 40.0);

        for &(label, scale_target) in &[("SMALL", SMALL), ("LARGE", LARGE)] {
            let exp = pow2_exp_for_scale(scale_target);
            let d = dlatm1(3, 1e3, 16, false, &mut rng, None);
            let a_unit = latms_sym(16, &d, &mut rng);
            let a_scaled = scale_mat_pow2(a_unit.as_ref(), exp);
            let eig = SymEig::factor(a_scaled.as_ref()).unwrap();
            let vals_unit: Vec<f64> = eig
                .eigenvalues()
                .iter()
                .map(|&v| scale_pow2(v, -exp))
                .collect();
            let (r_rec, r_orth) = dsyt21(a_unit.as_ref(), eig.eigenvectors(), &vals_unit).unwrap();
            assert!(
                r_rec < 40.0 && r_orth < 40.0,
                "SymEig {label}: rec={r_rec:.3} orth={r_orth:.3}"
            );
        }

        // 3. GenSymEig across boundary sizes (`dget51`–`52`).
        for &n in &[1_usize, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 128] {
            let da = dlatm1(3, 1e3, n, false, &mut rng, None);
            let db = dlatm1(3, 1e3, n, true, &mut rng, None);
            let a = latms_sym(n, &da, &mut rng);
            let b = latms_sym(n, &db, &mut rng);
            let geig = GenSymEig::factor(a.as_ref(), b.as_ref()).unwrap();
            let vals = geig.eigenvalues();
            assert_eq!(vals.len(), n);
            for w in vals.windows(2) {
                assert!(
                    w[0] <= w[1],
                    "GenSymEig eigenvalues not non-decreasing at n={n}"
                );
            }
            let (r51, r52) = dget51_52(a.as_ref(), b.as_ref(), geig.eigenvectors(), vals).unwrap();
            assert!(r51 < 60.0, "GenSymEig dget51 failed at n={n}: {r51:.3}");
            assert!(r52 < 60.0, "GenSymEig dget52 failed at n={n}: {r52:.3}");
        }
    }

    #[test]
    fn real_schur_and_eigenvalues_matgen_sweep() {
        let mut rng = SplitMix64::new(0x6f00_0006);

        // 1. Boundary sizes sweep with general `latms` and non-normal `latme` matrices.
        for &n in &[1_usize, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65] {
            let d = dlatm1(3, 1e3, n, true, &mut rng, None);
            let a = latms_general(n, n, &d, &mut rng);
            let schur = RealSchur::factor(a.as_ref()).unwrap();
            verify_quasi_upper_triangular(schur.t());
            let (r_rec, r_orth) = dhst01(a.as_ref(), schur.z(), schur.t()).unwrap();
            assert!(r_rec < 50.0, "RealSchur dhst01 recon at n={n}: {r_rec:.3}");
            assert!(r_orth < 50.0, "RealSchur dhst01 orth at n={n}: {r_orth:.3}");

            if n <= 33 {
                let reigs = real_eigenvalues(a.as_ref()).unwrap();
                let norm_a = mat_one_norm(a.as_ref()).max(1.0);
                match_complex_spectra(schur.eigenvalues(), &reigs, 1e-11 * norm_a);
            }
        }

        // 2. Non-normal `latme` eigenproblems with complex-conjugate pairs and graded eigenvectors.
        for &(n, cond_x) in &[(8_usize, 10.0), (17, 1e3), (32, 1e4)] {
            let a = latme_nonnormal(n, cond_x, &mut rng).unwrap();
            let schur = RealSchur::factor(a.as_ref()).unwrap();
            verify_quasi_upper_triangular(schur.t());
            let (r_rec, r_orth) = dhst01(a.as_ref(), schur.z(), schur.t()).unwrap();
            assert!(
                r_rec < 60.0 && r_orth < 60.0,
                "RealSchur latme n={n} cond_x={cond_x:e}: rec={r_rec:.3} orth={r_orth:.3}"
            );
            let reigs = real_eigenvalues(a.as_ref()).unwrap();
            let norm_a = mat_one_norm(a.as_ref()).max(1.0);
            match_complex_spectra(schur.eigenvalues(), &reigs, 1e-7 * norm_a);
        }

        // 3. `dlatb4` SMALL & LARGE extreme scale presets for RealSchur.
        for &(label, scale_target) in &[("SMALL", SMALL), ("LARGE", LARGE)] {
            let exp = pow2_exp_for_scale(scale_target);
            let d = dlatm1(3, 1e2, 9, true, &mut rng, None);
            let a_unit = latms_general(9, 9, &d, &mut rng);
            let a_scaled = scale_mat_pow2(a_unit.as_ref(), exp);
            let schur = RealSchur::factor(a_scaled.as_ref()).unwrap();
            verify_quasi_upper_triangular(schur.t());
            let t_unit = scale_mat_pow2(schur.t(), -exp);
            let (r_rec, r_orth) = dhst01(a_unit.as_ref(), schur.z(), t_unit.as_ref()).unwrap();
            assert!(
                r_rec < 50.0 && r_orth < 50.0,
                "RealSchur {label}: rec={r_rec:.3} orth={r_orth:.3}"
            );
        }
    }
}

#[cfg(feature = "sparse")]
mod sparse_matgen {
    use linearspan::{BandedCholesky, Workspace};

    use super::common::{
        BOUNDARY_SIZES, EPS, LARGE, SMALL, SplitMix64, badc1, pow2_exp_for_scale, rand_vec,
        scale_pow2, vec_one_norm,
    };

    /// Construct a strictly banded SPD matrix `A = L_true * L_true^T` with lower bandwidth `bw`
    /// and controlled diagonal conditioning `cond`.
    fn latms_banded_spd(n: usize, bw: usize, cond: f64, rng: &mut SplitMix64) -> Vec<Vec<f64>> {
        let sqrt_cond = cond.sqrt();
        let mut l_bands: Vec<Vec<f64>> = (0..=bw).map(|k| vec![0.0_f64; n - k]).collect();
        for j in 0..n {
            let diag = if n <= 1 {
                1.0
            } else {
                sqrt_cond.powf(-(j as f64) / ((n - 1) as f64))
            };
            l_bands[0][j] = diag;
            let scale = if bw == 0 {
                0.0
            } else {
                0.25 * diag / (bw as f64)
            };
            for (k, band) in l_bands.iter_mut().enumerate().skip(1) {
                if j + k < n {
                    band[j] = scale * rng.next_signed();
                }
            }
        }
        // Form exact lower bands of A = L_true * L_true^T.
        let mut a_bands: Vec<Vec<f64>> = (0..=bw).map(|k| vec![0.0_f64; n - k]).collect();
        for j in 0..n {
            for (d, a_band) in a_bands.iter_mut().enumerate().take(bw.min(n - 1 - j) + 1) {
                let i = j + d;
                let k_start = i.saturating_sub(bw);
                let mut sum = 0.0_f64;
                for col in k_start..=j {
                    sum += l_bands[i - col][col] * l_bands[j - col][col];
                }
                a_band[j] = sum;
            }
        }
        a_bands
    }

    fn banded_symv(lower_bands: &[&[f64]], x: &[f64]) -> Vec<f64> {
        let n = lower_bands[0].len();
        let bw = lower_bands.len() - 1;
        let mut y = vec![0.0_f64; n];
        for j in 0..n {
            y[j] += lower_bands[0][j] * x[j];
            for (k, band) in lower_bands.iter().enumerate().skip(1).take(bw) {
                if j + k < n {
                    let v = band[j];
                    y[j + k] += v * x[j];
                    y[j] += v * x[j + k];
                }
            }
        }
        y
    }

    fn banded_one_norm(lower_bands: &[&[f64]]) -> f64 {
        let n = lower_bands[0].len();
        let mut col_sums = vec![0.0_f64; n];
        for j in 0..n {
            col_sums[j] += lower_bands[0][j].abs();
            for (k, band) in lower_bands.iter().enumerate().skip(1) {
                if j + k < n {
                    let av = band[j].abs();
                    col_sums[j] += av;
                    col_sums[j + k] += av;
                }
            }
        }
        col_sums.into_iter().fold(0.0_f64, f64::max)
    }

    /// `dpbt01`: `||L * L^T - A||_1 / (n * ||A||_1 * eps)` for banded Cholesky factors.
    fn dpbt01(lower_bands: &[&[f64]], factor: &BandedCholesky) -> f64 {
        let n = lower_bands[0].len();
        let bw = lower_bands.len() - 1;
        let mut diff_col_sums = vec![0.0_f64; n];
        for j in 0..n {
            for (d, band) in lower_bands.iter().enumerate().take(bw.min(n - 1 - j) + 1) {
                let i = j + d;
                let k_start = i.saturating_sub(bw);
                let mut llt_ij = 0.0_f64;
                for col in k_start..=j {
                    llt_ij += factor.factor_entry(i, col) * factor.factor_entry(j, col);
                }
                let err = (llt_ij - band[j]).abs();
                diff_col_sums[j] += err;
                if i != j {
                    diff_col_sums[i] += err;
                }
            }
        }
        let diff_norm = diff_col_sums.into_iter().fold(0.0_f64, f64::max);
        let norm_a = banded_one_norm(lower_bands);
        if norm_a == 0.0 {
            return diff_norm;
        }
        diff_norm / ((n as f64) * norm_a * EPS)
    }

    /// `dget07` componentwise backward error for banded SPD solves.
    fn dget07_banded(lower_bands: &[&[f64]], x: &[f64], b: &[f64]) -> f64 {
        let n = lower_bands[0].len();
        let mut ax = vec![0.0_f64; n];
        let mut abs_ax = vec![0.0_f64; n];
        for j in 0..n {
            let d = lower_bands[0][j];
            ax[j] += d * x[j];
            abs_ax[j] += d.abs() * x[j].abs();
            for (k, band) in lower_bands.iter().enumerate().skip(1) {
                if j + k < n {
                    let v = band[j];
                    ax[j + k] += v * x[j];
                    ax[j] += v * x[j + k];
                    abs_ax[j + k] += v.abs() * x[j].abs();
                    abs_ax[j] += v.abs() * x[j + k].abs();
                }
            }
        }
        let mut worst = 0.0_f64;
        for i in 0..n {
            let den = abs_ax[i] + b[i].abs();
            if den > 0.0 {
                worst = worst.max((b[i] - ax[i]).abs() / (den * EPS));
            }
        }
        worst
    }

    #[test]
    fn banded_cholesky_and_refined_solve_matgen_sweep() {
        let mut rng = SplitMix64::new(0x7a00_0007);
        let mut ws = Workspace::new();

        // 1. Boundary sizes x bandwidths (including diagonal, tridiagonal, pentadiagonal, general).
        for &n in BOUNDARY_SIZES {
            for &raw_bw in &[0_usize, 1, 2, 3, 5, 8] {
                if raw_bw >= n {
                    continue;
                }
                let bands = latms_banded_spd(n, raw_bw, 1e4, &mut rng);
                let refs: Vec<&[f64]> = bands.iter().map(Vec::as_slice).collect();
                let factor = BandedCholesky::factor(&refs).unwrap();

                assert!(dpbt01(&refs, &factor) < 30.0);

                let b = banded_symv(&refs, &rand_vec(n, &mut rng));
                let x = factor.solve(&b).unwrap();
                let ax = banded_symv(&refs, &x);
                let res: Vec<f64> = b.iter().zip(&ax).map(|(bi, axi)| bi - axi).collect();
                let r02 = vec_one_norm(&res)
                    / (banded_one_norm(&refs) * vec_one_norm(&x).max(1e-300) * EPS);
                assert!(r02 < 30.0);

                let mut x_ref = vec![0.0_f64; n];
                factor
                    .solve_refined_into(&refs, &b, &mut x_ref, &mut ws)
                    .unwrap();
                assert!(dget07_banded(&refs, &x_ref, &b) < 30.0);
            }
        }

        // 2. Ill-conditioned (`BADC1`) + extreme scale (`SMALL` / `LARGE`) banded SPD refinement.
        let bands_bad = latms_banded_spd(33, 3, badc1(), &mut rng);
        let refs_bad: Vec<&[f64]> = bands_bad.iter().map(Vec::as_slice).collect();
        let factor_bad = BandedCholesky::factor(&refs_bad).unwrap();
        assert!(dpbt01(&refs_bad, &factor_bad) < 30.0);
        let x_true: Vec<f64> = (0..33).map(|_| rng.next_signed()).collect();
        let b_bad = banded_symv(&refs_bad, &x_true);
        let mut x_ref = vec![0.0_f64; 33];
        factor_bad
            .solve_refined_into(&refs_bad, &b_bad, &mut x_ref, &mut ws)
            .unwrap();
        let r07 = dget07_banded(&refs_bad, &x_ref, &b_bad);
        assert!(r07 < 30.0, "BandedCholesky BADC1 dget07 ratio={r07:.3}");

        for &(label, scale_target) in &[("SMALL", SMALL), ("LARGE", LARGE)] {
            let exp = pow2_exp_for_scale(scale_target) & !1;
            let bands_unit = latms_banded_spd(17, 2, 1e3, &mut rng);
            let bands_scaled: Vec<Vec<f64>> = bands_unit
                .iter()
                .map(|band| band.iter().map(|&v| scale_pow2(v, exp)).collect())
                .collect();
            let refs_unit: Vec<&[f64]> = bands_unit.iter().map(Vec::as_slice).collect();
            let refs_scaled: Vec<&[f64]> = bands_scaled.iter().map(Vec::as_slice).collect();
            let factor = BandedCholesky::factor(&refs_scaled).unwrap();
            let x_true: Vec<f64> = (0..17).map(|_| rng.next_signed()).collect();
            let b_unit = banded_symv(&refs_unit, &x_true);
            let b_scaled: Vec<f64> = b_unit.iter().map(|&v| scale_pow2(v, exp)).collect();
            let mut x_out = vec![0.0_f64; 17];
            factor
                .solve_refined_into(&refs_scaled, &b_scaled, &mut x_out, &mut ws)
                .unwrap();
            let r07 = dget07_banded(&refs_unit, &x_out, &b_unit);
            assert!(r07 < 30.0, "BandedCholesky {label} dget07 ratio={r07:.3}");
        }
    }
}
