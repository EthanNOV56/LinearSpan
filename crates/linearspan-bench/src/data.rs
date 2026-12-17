//! Deterministic matrix and sparse-graph generators plus `linearspan` <-> `faer` adapters.

use faer::sparse::{SparseColMat, Triplet};
use linearspan::{Col, CscMat, Mat, MatRef};

/// Deterministic SplitMix64 PRNG (zero external dependencies).
pub(crate) struct Rng {
    state: u64,
}

impl Rng {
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

    /// Uniform in `[-1.0, 1.0)`.
    pub(crate) fn next_sym(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u01 = (bits as f64) * (1.0 / ((1_u64 << 53) as f64));
        2.0 * u01 - 1.0
    }
}

pub(crate) fn gen_dense(nrows: usize, ncols: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    Mat::from_fn(nrows, ncols, |_, _| rng.next_sym())
}

pub(crate) fn gen_dense_row_major(nrows: usize, ncols: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    Mat::from_fn_row_major(nrows, ncols, |_, _| rng.next_sym())
}

pub(crate) fn gen_col(n: usize, seed: u64) -> Col<f64> {
    let mut rng = Rng::new(seed);
    Col::from_fn(n, |_| rng.next_sym())
}

/// Generate a well-conditioned symmetric matrix (`A = 0.5 * (B + B^T)`).
pub(crate) fn gen_symmetric(n: usize, seed: u64) -> Mat<f64> {
    let b = gen_dense(n, n, seed);
    Mat::from_fn(n, n, |i, j| 0.5 * (b[(i, j)] + b[(j, i)]))
}

/// Generate a strictly diagonally dominant SPD matrix (`kappa` well-controlled for large `n`).
pub(crate) fn gen_spd(n: usize, seed: u64) -> Mat<f64> {
    let mut rng = Rng::new(seed);
    let mut a = Mat::<f64>::zeros(n, n);
    let scale = 1.0 / (n as f64).sqrt();
    for j in 0..n {
        for i in (j + 1)..n {
            let v = rng.next_sym() * scale;
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
    for i in 0..n {
        let mut row_abs = 0.0_f64;
        for j in 0..n {
            if i != j {
                row_abs += a[(i, j)].abs();
            }
        }
        a[(i, i)] = row_abs + 2.0;
    }
    a
}

/// Generate an invertible general nonsymmetric matrix with strong diagonal stability.
pub(crate) fn gen_invertible(n: usize, seed: u64) -> Mat<f64> {
    let mut a = gen_dense(n, n, seed);
    let shift = (n as f64).sqrt() + 2.0;
    for i in 0..n {
        a[(i, i)] += shift;
    }
    a
}

pub(crate) fn ls_to_faer(a: MatRef<'_, f64>) -> faer::Mat<f64> {
    faer::Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)])
}

pub(crate) fn col_to_faer_mat(v: &[f64]) -> faer::Mat<f64> {
    faer::Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// Build lower-triangle bands `(d0, d1, d2)` for the Hodrick-Prescott filter SPD operator
/// `A = I + lambda * D_2^T D_2` of dimension `n >= 4` (`b = 2`, pentadiagonal).
pub(crate) fn build_hp_filter_bands(n: usize, lambda: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut d0 = vec![1.0_f64; n];
    let mut d1 = vec![0.0_f64; n.saturating_sub(1)];
    let mut d2 = vec![0.0_f64; n.saturating_sub(2)];
    for k in 0..n.saturating_sub(2) {
        // Each second-difference row has stencil [1, -2, 1] on indices (k, k+1, k+2).
        d0[k] += lambda;
        d0[k + 1] += 4.0 * lambda;
        d0[k + 2] += lambda;

        d1[k] += -2.0 * lambda;
        d1[k + 1] += -2.0 * lambda;

        d2[k] += lambda;
    }
    (d0, d1, d2)
}

/// Build the equivalent `faer::sparse::SparseColMat<usize, f64>` for the HP filter operator.
pub(crate) fn build_hp_filter_faer_sparse(
    n: usize,
    lambda: f64,
) -> Result<SparseColMat<usize, f64>, String> {
    let (d0, d1, d2) = build_hp_filter_bands(n, lambda);
    let mut triplets = Vec::with_capacity(5 * n);
    for (i, &val) in d0.iter().enumerate() {
        triplets.push(Triplet::new(i, i, val));
    }
    for (i, &val) in d1.iter().enumerate() {
        triplets.push(Triplet::new(i + 1, i, val));
        triplets.push(Triplet::new(i, i + 1, val));
    }
    for (i, &val) in d2.iter().enumerate() {
        triplets.push(Triplet::new(i + 2, i, val));
        triplets.push(Triplet::new(i, i + 2, val));
    }
    SparseColMat::try_new_from_triplets(n, n, &triplets)
        .map_err(|e| format!("faer HP sparse creation failed: {e:?}"))
}

/// Build an SPD 2D `grid x grid` 5-point Laplacian (`L + diag_shift * I`) in both LinearSpan
/// `CscMat` and `faer::sparse::SparseColMat<usize, f64>`.
pub(crate) fn build_grid_laplacian_2d(
    grid: usize,
    diag_shift: f64,
) -> Result<(CscMat, SparseColMat<usize, f64>), String> {
    let n = grid * grid;
    let mut ls_triplets = Vec::with_capacity(5 * n);
    let mut faer_triplets = Vec::with_capacity(5 * n);
    for r in 0..grid {
        for c in 0..grid {
            let idx = r * grid + c;
            let mut deg = 0.0_f64;
            if r > 0 {
                let nb = (r - 1) * grid + c;
                ls_triplets.push((nb, idx, -1.0));
                faer_triplets.push(Triplet::new(nb, idx, -1.0));
                deg += 1.0;
            }
            if r + 1 < grid {
                let nb = (r + 1) * grid + c;
                ls_triplets.push((nb, idx, -1.0));
                faer_triplets.push(Triplet::new(nb, idx, -1.0));
                deg += 1.0;
            }
            if c > 0 {
                let nb = r * grid + (c - 1);
                ls_triplets.push((nb, idx, -1.0));
                faer_triplets.push(Triplet::new(nb, idx, -1.0));
                deg += 1.0;
            }
            if c + 1 < grid {
                let nb = r * grid + (c + 1);
                ls_triplets.push((nb, idx, -1.0));
                faer_triplets.push(Triplet::new(nb, idx, -1.0));
                deg += 1.0;
            }
            ls_triplets.push((idx, idx, deg + diag_shift));
            faer_triplets.push(Triplet::new(idx, idx, deg + diag_shift));
        }
    }
    let ls_mat = CscMat::from_triplets(n, n, &ls_triplets)
        .map_err(|e| format!("linearspan CscMat failed: {e}"))?;
    let faer_mat = SparseColMat::try_new_from_triplets(n, n, &faer_triplets)
        .map_err(|e| format!("faer SparseColMat failed: {e:?}"))?;
    Ok((ls_mat, faer_mat))
}

pub(crate) fn rel_frob_diff_ls_vs_faer(a: MatRef<'_, f64>, b: faer::MatRef<'_, f64>) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let d = a[(i, j)] - b[(i, j)];
            diff_sq += d * d;
            ref_sq += b[(i, j)] * b[(i, j)];
        }
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1.0)
}

pub(crate) fn rel_vec_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        diff_sq += d * d;
        ref_sq += y * y;
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1.0)
}

pub(crate) fn ortho_err(q: MatRef<'_, f64>) -> Result<f64, String> {
    let k = q.ncols();
    let qtq = linearspan::blas::gemm(q.transpose(), q, linearspan::Par::Seq)
        .map_err(|e| format!("gemm failed: {e}"))?;
    let mut sum_sq = 0.0_f64;
    for j in 0..k {
        for i in 0..k {
            let target = if i == j { 1.0 } else { 0.0 };
            let d = qtq[(i, j)] - target;
            sum_sq += d * d;
        }
    }
    Ok(sum_sq.sqrt())
}
