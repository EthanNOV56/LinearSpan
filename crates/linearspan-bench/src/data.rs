//! Deterministic matrix and sparse-graph generators plus `linearspan` <-> `faer` adapters.

use faer::sparse::{SparseColMat, Triplet};
use linearspan::{Col, CscMat, CsrMat, Mat, MatRef};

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

/// Generate a contractive, well-conditioned invertible matrix (`||A||_2 < 0.5`, `kappa(A) < 4`)
/// for discrete Sylvester benchmarks (`X - A X B = C`).
pub(crate) fn gen_contractive(n: usize, seed: u64) -> Mat<f64> {
    let scale = 0.12 / (n as f64).sqrt();
    let mut rng = Rng::new(seed);
    Mat::from_fn(n, n, |i, j| {
        let diag = if i == j { 0.30 } else { 0.0 };
        diag + scale * rng.next_sym()
    })
}

/// Generate a strictly SPD Kac-Murdock-Szego Toeplitz first column `r_k = rho^k`.
pub(crate) fn gen_spd_toeplitz_first_col(len: usize, rho: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(len);
    let mut val = 1.0_f64;
    for _ in 0..len {
        out.push(val);
        val *= rho;
    }
    out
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

/// Build an SPD 2D `grid x grid` 5-point Laplacian (`L + diag_shift * I`) in both LinearSpan
/// `CsrMat<f64>` (strictly increasing column indices per row) and `faer::sparse::SparseColMat`.
pub(crate) fn build_grid_laplacian_2d_csr(
    grid: usize,
    diag_shift: f64,
) -> Result<(CsrMat<f64>, SparseColMat<usize, f64>), String> {
    let n = grid * grid;
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    let mut faer_triplets = Vec::with_capacity(5 * n);
    indptr.push(0);
    for r in 0..grid {
        for c in 0..grid {
            let idx = r * grid + c;
            let deg = f64::from(r > 0)
                + f64::from(r + 1 < grid)
                + f64::from(c > 0)
                + f64::from(c + 1 < grid);
            if r > 0 {
                let nb = (r - 1) * grid + c;
                indices.push(nb as u32);
                values.push(-1.0);
                faer_triplets.push(Triplet::new(idx, nb, -1.0));
            }
            if c > 0 {
                let nb = r * grid + (c - 1);
                indices.push(nb as u32);
                values.push(-1.0);
                faer_triplets.push(Triplet::new(idx, nb, -1.0));
            }
            indices.push(idx as u32);
            values.push(deg + diag_shift);
            faer_triplets.push(Triplet::new(idx, idx, deg + diag_shift));
            if c + 1 < grid {
                let nb = r * grid + (c + 1);
                indices.push(nb as u32);
                values.push(-1.0);
                faer_triplets.push(Triplet::new(idx, nb, -1.0));
            }
            if r + 1 < grid {
                let nb = (r + 1) * grid + c;
                indices.push(nb as u32);
                values.push(-1.0);
                faer_triplets.push(Triplet::new(idx, nb, -1.0));
            }
            indptr.push(indices.len());
        }
    }
    let csr = CsrMat::new(n, n, indptr, indices, values)
        .map_err(|e| format!("linearspan CsrMat failed: {e}"))?;
    let faer_mat = SparseColMat::try_new_from_triplets(n, n, &faer_triplets)
        .map_err(|e| format!("faer SparseColMat failed: {e:?}"))?;
    Ok((csr, faer_mat))
}

/// Build an SPD 3D `side x side x side` 7-point Poisson Laplacian (`L + diag_shift * I`) in both
/// LinearSpan `CscMat` and `faer::sparse::SparseColMat<usize, f64>`.
pub(crate) fn build_grid_laplacian_3d(
    side: usize,
    diag_shift: f64,
) -> Result<(CscMat, SparseColMat<usize, f64>), String> {
    let plane = side * side;
    let n = plane * side;
    let mut ls_triplets = Vec::with_capacity(7 * n);
    let mut faer_triplets = Vec::with_capacity(7 * n);
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let idx = z * plane + y * side + x;
                let mut deg = 0.0_f64;
                let mut push_nb = |nb: usize| {
                    ls_triplets.push((nb, idx, -1.0));
                    faer_triplets.push(Triplet::new(nb, idx, -1.0));
                    deg += 1.0;
                };
                if z > 0 {
                    push_nb(idx - plane);
                }
                if z + 1 < side {
                    push_nb(idx + plane);
                }
                if y > 0 {
                    push_nb(idx - side);
                }
                if y + 1 < side {
                    push_nb(idx + side);
                }
                if x > 0 {
                    push_nb(idx - 1);
                }
                if x + 1 < side {
                    push_nb(idx + 1);
                }
                ls_triplets.push((idx, idx, deg + diag_shift));
                faer_triplets.push(Triplet::new(idx, idx, deg + diag_shift));
            }
        }
    }
    let ls_mat = CscMat::from_triplets(n, n, &ls_triplets)
        .map_err(|e| format!("linearspan 3D CscMat failed: {e}"))?;
    let faer_mat = SparseColMat::try_new_from_triplets(n, n, &faer_triplets)
        .map_err(|e| format!("faer 3D SparseColMat failed: {e:?}"))?;
    Ok((ls_mat, faer_mat))
}

/// Sum of squares in units of the largest term, as in LAPACK xLASSQ.
#[derive(Default)]
struct ScaledNorm {
    scale: f64,
    squares: f64,
}

impl ScaledNorm {
    fn add(&mut self, magnitude: f64, weight: f64) {
        if magnitude > self.scale {
            let ratio = self.scale / magnitude;
            self.squares = self.squares * ratio * ratio + weight;
            self.scale = magnitude;
        } else if magnitude > 0.0 {
            let ratio = magnitude / self.scale;
            self.squares += weight * ratio * ratio;
        }
    }
}

/// Relative L2 error, or absolute L2 error for a zero reference.
/// Invalid comparisons and unrepresentable nonzero errors fail every finite tolerance.
fn relative_error(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut diff = ScaledNorm::default();
    let mut reference = ScaledNorm::default();
    for (x, y) in pairs {
        if !x.is_finite() || !y.is_finite() {
            return f64::INFINITY;
        }
        reference.add(y.abs(), 1.0);
        let d = (x - y).abs();
        if d.is_finite() {
            diff.add(d, 1.0);
        } else {
            // Opposite signs near MAX. Halve before subtraction and restore in the weight.
            diff.add((0.5 * x - 0.5 * y).abs(), 4.0);
        }
    }
    if reference.scale == 0.0 || diff.scale == 0.0 {
        return diff.scale * diff.squares.sqrt();
    }
    let factor = (diff.squares / reference.squares).sqrt();
    let ratio = diff.scale / reference.scale;
    // Shift by 64 bits when the intermediate ratio exceeds the normal range.
    let shift = 2.0_f64.powi(64);
    let error = if ratio.is_infinite() {
        ((diff.scale / shift) / reference.scale * factor) * shift
    } else if ratio < f64::MIN_POSITIVE {
        ((diff.scale * shift) / reference.scale * factor) / shift
    } else {
        ratio * factor
    };
    if error == 0.0 { f64::INFINITY } else { error }
}

pub(crate) fn rel_frob_diff_ls_vs_faer(a: MatRef<'_, f64>, b: faer::MatRef<'_, f64>) -> f64 {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return f64::INFINITY;
    }
    relative_error((0..a.ncols()).flat_map(|j| (0..a.nrows()).map(move |i| (a[(i, j)], b[(i, j)]))))
}

pub(crate) fn rel_frob_diff_ls(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return f64::INFINITY;
    }
    relative_error((0..a.ncols()).flat_map(|j| (0..a.nrows()).map(move |i| (a[(i, j)], b[(i, j)]))))
}

pub(crate) fn rel_vec_diff(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    relative_error(a.iter().copied().zip(b.iter().copied()))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_comparisons() {
        assert!(rel_vec_diff(&[1.0], &[1.0, 2.0]).is_infinite());
        let a = Mat::<f64>::zeros(2, 1);
        let b = faer::Mat::<f64>::zeros(1, 2);
        assert!(rel_frob_diff_ls_vs_faer(a.as_ref(), b.as_ref()).is_infinite());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(rel_vec_diff(&[invalid], &[1.0]).is_infinite());
            assert!(rel_vec_diff(&[1.0], &[invalid]).is_infinite());
            let b = faer::Mat::from_fn(2, 1, |_, _| invalid);
            assert!(rel_frob_diff_ls_vs_faer(a.as_ref(), b.as_ref()).is_infinite());
        }
    }

    #[test]
    fn relative_error_survives_extreme_scales() {
        for x in [f64::from_bits(1), 1e-250, 1e250, f64::MAX] {
            assert_eq!(rel_vec_diff(&[-x, x], &[x, -x]), 2.0);
            assert_eq!(rel_vec_diff(&[0.0], &[x]), 1.0);
            let a = Mat::from_fn(2, 2, |_, _| -x);
            let b = faer::Mat::from_fn(2, 2, |_, _| x);
            assert_eq!(rel_frob_diff_ls_vs_faer(a.as_ref(), b.as_ref()), 2.0);
        }
        assert_eq!(rel_vec_diff(&[3.0, 4.0], &[0.0, 0.0]), 5.0);
        assert_eq!(rel_vec_diff(&[1.0, 1e-250], &[1.0, 0.0]), 1e-250);
        assert!(rel_vec_diff(&[f64::MAX, 1e-250], &[f64::MAX, 0.0]).is_infinite());
    }

    #[test]
    fn sparse_csr_and_3d_generators_are_canonical() {
        let (csr, csc_f) = build_grid_laplacian_2d_csr(4, 0.01).unwrap();
        assert_eq!((csr.nrows(), csr.ncols()), (16, 16));
        assert_eq!(csr.nnz(), csc_f.compute_nnz());
        let (csc3, csc3_f) = build_grid_laplacian_3d(4, 0.01).unwrap();
        assert_eq!((csc3.nrows(), csc3.ncols()), (64, 64));
        assert_eq!(csc3.nnz(), csc3_f.compute_nnz());
        let r = gen_spd_toeplitz_first_col(5, 0.85);
        assert_eq!(r.len(), 5);
        assert_eq!(r[0], 1.0);
        let c = gen_contractive(4, 7);
        assert_eq!(rel_frob_diff_ls(c.as_ref(), c.as_ref()), 0.0);
    }
}
