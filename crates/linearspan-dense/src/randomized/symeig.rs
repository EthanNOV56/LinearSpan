//! Truncated randomized symmetric eigendecomposition ([`RandomizedSymEig`]) and reusable buffer
//! ([`RandomizedSymEigBuffer`]) via QR-stabilized subspace iteration and Rayleigh–Ritz projection.

use linearspan_blas::{blas3::gemm_workspace_bytes, gemm_into};
use linearspan_core::{Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace};

use super::{
    copy_scaled_omega, fill_identity_basis, prng, scale_by_pow2_i64, should_batch_par,
    strip_gemm_symmetric_into, strip_gemm_workspace_bytes, validate_and_scan_bounds,
    validate_and_scan_symmetric_bounds,
};
use crate::qr::{UnpivotedQr, UnpivotedQrBuffer};
use crate::reuse::{resize, resize_mat};
use crate::symeig::{SymEig, SymEigBuffer};
use crate::{centered_spectrum_shift, ilog2_floor_pos, pow2_f64, validate_non_empty_square_mat};

/// Truncated rank-`k` real symmetric eigendecomposition $A_{\text{sym}} \approx V \Lambda V^\top$
/// of the symmetric part $A_{\text{sym}} = \frac{1}{2}(A + A^\top)$, retaining the `k`
/// largest-magnitude eigenpairs ($|\lambda_0| \ge |\lambda_1| \ge \dots \ge |\lambda_{k-1}|$).
///
/// Equal-magnitude ties ($|\lambda_i| = |\lambda_j|$) are ordered deterministically with positive
/// eigenvalues before negative eigenvalues ($+\lambda$ before $-\lambda$).
#[derive(Debug, Clone)]
pub struct RandomizedSymEig {
    pub(super) eigenvalues: Vec<f64>,
    pub(super) eigenvectors: Mat<f64>,
    pub(super) dim: usize,
    pub(super) rank: usize,
}

/// Reusable factor and scratch storage for zero-allocation [`RandomizedSymEig::factor_into`] loops.
pub struct RandomizedSymEigBuffer {
    pub(super) output: RandomizedSymEig,
    omega_mat: Mat<f64>,
    y_mat: Mat<f64>,
    q_mat: Mat<f64>,
    b_mat: Mat<f64>,
    v_small_top: Mat<f64>,
    order_buf: Vec<usize>,
    qr_buf: UnpivotedQrBuffer,
    small_eig_buf: SymEigBuffer,
}

impl RandomizedSymEigBuffer {
    /// Creates an empty reusable buffer with zero initial heap allocations.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for RandomizedSymEigBuffer {
    fn default() -> Self {
        Self {
            output: RandomizedSymEig {
                eigenvalues: Vec::new(),
                eigenvectors: Mat::default(),
                dim: 0,
                rank: 0,
            },
            omega_mat: Mat::default(),
            y_mat: Mat::default(),
            q_mat: Mat::default(),
            b_mat: Mat::default(),
            v_small_top: Mat::default(),
            order_buf: Vec::new(),
            qr_buf: UnpivotedQrBuffer::new(),
            small_eig_buf: SymEigBuffer::new(),
        }
    }
}

impl core::fmt::Debug for RandomizedSymEigBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RandomizedSymEigBuffer")
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
struct FactorParams<'a> {
    context: &'a str,
    rank: usize,
    n_power_iters: usize,
    reusable: bool,
}

enum SketchSource<'a> {
    Seed { seed: u64, oversampling: usize },
    Omega(MatRef<'a, f64>),
}

fn validate_symeig_dims(context: &str, a: MatRef<'_, f64>, rank: usize) -> Result<usize> {
    let n = validate_non_empty_square_mat(context, a)?;
    if n.checked_mul(n).is_none() {
        return Err(Error::InvalidInput {
            detail: format!("{context}: matrix dimensions {n}x{n} overflow usize"),
        });
    }
    if rank == 0 || rank > n {
        return Err(Error::InvalidInput {
            detail: format!("{context}: rank must satisfy 1 <= rank <= {n}, got {rank}"),
        });
    }
    Ok(n)
}

/// Sort `order_buf` (`len == evals.len()`) by descending `|lambda|`, then descending signed
/// `lambda` (`+lambda` before `-lambda`), then ascending source index.
fn sort_eigenpair_indices(evals: &[f64], order_buf: &mut [usize]) {
    for (idx, slot) in order_buf.iter_mut().enumerate() {
        *slot = idx;
    }
    order_buf.sort_unstable_by(|&i, &j| {
        let li = evals[i];
        let lj = evals[j];
        lj.abs()
            .total_cmp(&li.abs())
            .then_with(|| lj.total_cmp(&li))
            .then_with(|| i.cmp(&j))
    });
}

fn select_top_from_full_symeig(
    eig: &SymEig,
    rank: usize,
    order_buf: &mut [usize],
    out: &mut RandomizedSymEig,
) {
    let evals = eig.eigenvalues();
    let full_vecs = eig.eigenvectors();
    let n = evals.len();
    sort_eigenpair_indices(evals, &mut order_buf[..n]);
    for col_out in 0..rank {
        let src = order_buf[col_out];
        let ev = evals[src];
        out.eigenvalues[col_out] = if ev == 0.0 { 0.0 } else { ev };
        for r in 0..n {
            out.eigenvectors[(r, col_out)] = full_vecs[(r, src)];
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal symmetric operator dispatch avoids allocating an extra parameter struct."
)]
#[inline]
fn apply_sym_scaled_op(
    a: MatRef<'_, f64>,
    shift: i32,
    is_symmetric: bool,
    raw_max_abs: f64,
    sym_max_abs: f64,
    x: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    if shift == 0 && is_symmetric {
        gemm_into(0.0, out, 1.0, a, x, par, ws)
    } else if shift == 0 && raw_max_abs <= pow2_f64(400) && raw_max_abs <= 16.0 * sym_max_abs {
        gemm_into(0.0, out.reborrow_mut(), 0.5, a, x, par, ws)?;
        gemm_into(1.0, out, 0.5, a.transpose(), x, par, ws)
    } else {
        strip_gemm_symmetric_into(a, shift, x, out, par, ws)
    }
}

impl RandomizedSymEigBuffer {
    fn preallocate_subspace_ws(
        n: usize,
        ell: usize,
        rank: usize,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let peak = gemm_workspace_bytes(n, ell, n, par)?
            .max(gemm_workspace_bytes(ell, ell, n, par)?)
            .max(gemm_workspace_bytes(n, rank, ell, par)?)
            .max(strip_gemm_workspace_bytes(n, ell, n, par)?);
        ws.preallocate(peak)
    }

    fn warm_subspace_zero(&mut self, ell: usize, par: Par, ws: &mut Workspace) -> Result<()> {
        self.y_mat.as_mut().fill(0.0);
        let qr = UnpivotedQr::factor_into(self.y_mat.as_ref(), par, &mut self.qr_buf, ws)?;
        ws.preallocate(qr.q_cols_workspace_bytes(ell)?)?;
        self.b_mat.as_mut().fill(0.0);
        let _ = SymEig::factor_into(self.b_mat.as_ref(), par, &mut self.small_eig_buf, ws)?;
        Ok(())
    }

    fn compute(
        &mut self,
        params: FactorParams<'_>,
        a: MatRef<'_, f64>,
        source: SketchSource<'_>,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let FactorParams {
            context,
            rank,
            n_power_iters,
            reusable,
        } = params;
        let n = validate_symeig_dims(context, a, rank)?;

        if let SketchSource::Omega(omega) = source {
            if omega.nrows() != n {
                return Err(Error::DimensionMismatch {
                    context: format!("{context}: omega rows must match a.nrows()"),
                    expected: n,
                    actual: omega.nrows(),
                });
            }
            if omega.nrows().checked_mul(omega.ncols()).is_none() {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "{context}: omega dimensions {}x{} overflow usize",
                        omega.nrows(),
                        omega.ncols()
                    ),
                });
            }
            if omega.ncols() < rank {
                return Err(Error::InvalidInput {
                    detail: format!(
                        "{context}: omega.ncols() ({}) must be at least rank ({rank})",
                        omega.ncols()
                    ),
                });
            }
        }

        let (sym_min_nz, sym_max_abs, raw_max_abs, is_symmetric) =
            validate_and_scan_symmetric_bounds(a)?;
        let omega_eff = match source {
            SketchSource::Seed { .. } => None,
            SketchSource::Omega(omega) => {
                let _ = validate_and_scan_bounds("omega", omega)?;
                Some(omega.subcols(0, omega.ncols().min(n))?)
            }
        };

        let ell = match source {
            SketchSource::Seed { oversampling, .. } => rank.saturating_add(oversampling).min(n),
            SketchSource::Omega(omega) => omega.ncols().min(n),
        };

        resize(&mut self.output.eigenvalues, rank, 0.0)?;
        resize_mat(&mut self.output.eigenvectors, n, rank)?;
        resize(&mut self.order_buf, ell, 0)?;
        self.output.dim = n;
        self.output.rank = rank;

        if ell == n {
            let eig = SymEig::factor_into(a, par, &mut self.small_eig_buf, ws)?;
            select_top_from_full_symeig(eig, rank, &mut self.order_buf, &mut self.output);
            return Ok(());
        }

        resize_mat(&mut self.omega_mat, n, ell)?;
        resize_mat(&mut self.y_mat, n, ell)?;
        resize_mat(&mut self.q_mat, n, ell)?;
        resize_mat(&mut self.b_mat, ell, ell)?;
        resize_mat(&mut self.v_small_top, ell, rank)?;
        if reusable {
            Self::preallocate_subspace_ws(n, ell, rank, par, ws)?;
        }

        if sym_max_abs == 0.0 {
            if reusable {
                self.warm_subspace_zero(ell, par, ws)?;
            }
            self.output.eigenvalues.fill(0.0);
            fill_identity_basis(self.output.eigenvectors.as_mut());
            return Ok(());
        }

        let shift =
            centered_spectrum_shift(ilog2_floor_pos(sym_min_nz), ilog2_floor_pos(sym_max_abs));

        match source {
            SketchSource::Seed { seed, .. } => {
                prng::fill_standard_normal_mat(self.omega_mat.as_mut(), seed, par);
                apply_sym_scaled_op(
                    a,
                    shift,
                    is_symmetric,
                    raw_max_abs,
                    sym_max_abs,
                    self.omega_mat.as_ref(),
                    self.y_mat.as_mut(),
                    par,
                    ws,
                )?;
            }
            SketchSource::Omega(_) => {
                let Some(omega_sub) = omega_eff else {
                    return Err(Error::InvalidInput {
                        detail: format!("{context}: missing sketch matrix"),
                    });
                };
                let (om_min_nz, om_max_abs) = validate_and_scan_bounds("omega", omega_sub)?;
                if om_max_abs == 0.0 {
                    self.y_mat.as_mut().fill(0.0);
                } else {
                    let om_shift = centered_spectrum_shift(
                        ilog2_floor_pos(om_min_nz),
                        ilog2_floor_pos(om_max_abs),
                    );
                    if om_shift == 0 {
                        apply_sym_scaled_op(
                            a,
                            shift,
                            is_symmetric,
                            raw_max_abs,
                            sym_max_abs,
                            omega_sub,
                            self.y_mat.as_mut(),
                            par,
                            ws,
                        )?;
                    } else {
                        copy_scaled_omega(omega_sub, om_shift, self.omega_mat.as_mut());
                        apply_sym_scaled_op(
                            a,
                            shift,
                            is_symmetric,
                            raw_max_abs,
                            sym_max_abs,
                            self.omega_mat.as_ref(),
                            self.y_mat.as_mut(),
                            par,
                            ws,
                        )?;
                    }
                }
            }
        }

        let qr = UnpivotedQr::factor_into(self.y_mat.as_ref(), par, &mut self.qr_buf, ws)?;
        if reusable {
            ws.preallocate(qr.q_cols_workspace_bytes(ell)?)?;
        }
        qr.q_cols_into(0..ell, self.q_mat.as_mut(), ws)?;

        for _ in 0..n_power_iters {
            apply_sym_scaled_op(
                a,
                shift,
                is_symmetric,
                raw_max_abs,
                sym_max_abs,
                self.q_mat.as_ref(),
                self.y_mat.as_mut(),
                par,
                ws,
            )?;
            let qr = UnpivotedQr::factor_into(self.y_mat.as_ref(), par, &mut self.qr_buf, ws)?;
            qr.q_cols_into(0..ell, self.q_mat.as_mut(), ws)?;
        }

        // Rayleigh-Ritz projection: B = sym(Q^T * op(A_sym) * Q).
        apply_sym_scaled_op(
            a,
            shift,
            is_symmetric,
            raw_max_abs,
            sym_max_abs,
            self.q_mat.as_ref(),
            self.y_mat.as_mut(),
            par,
            ws,
        )?;
        gemm_into(
            0.0,
            self.b_mat.as_mut(),
            1.0,
            self.q_mat.as_ref().transpose(),
            self.y_mat.as_ref(),
            par,
            ws,
        )?;
        for j in 0..ell {
            for i in (j + 1)..ell {
                let avg = 0.5 * (self.b_mat[(i, j)] + self.b_mat[(j, i)]);
                self.b_mat[(i, j)] = avg;
                self.b_mat[(j, i)] = avg;
            }
        }

        let small_eig = SymEig::factor_into(self.b_mat.as_ref(), par, &mut self.small_eig_buf, ws)?;
        let evals = small_eig.eigenvalues();
        let small_vecs = small_eig.eigenvectors();
        sort_eigenpair_indices(evals, &mut self.order_buf[..ell]);

        for col_out in 0..rank {
            let src = self.order_buf[col_out];
            let raw_ev = if evals[src] == 0.0 { 0.0 } else { evals[src] };
            let ev = scale_by_pow2_i64(raw_ev, -i64::from(shift));
            if !ev.is_finite() || (col_out == 0 && shift > 0 && raw_ev != 0.0 && ev == 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "{context}: eigenvalue {col_out} left finite representable f64 range"
                    ),
                });
            }
            self.output.eigenvalues[col_out] = if ev == 0.0 { 0.0 } else { ev };
            for r in 0..ell {
                self.v_small_top[(r, col_out)] = small_vecs[(r, src)];
            }
        }

        gemm_into(
            0.0,
            self.output.eigenvectors.as_mut(),
            1.0,
            self.q_mat.as_ref(),
            self.v_small_top.as_ref(),
            par,
            ws,
        )
    }
}

impl RandomizedSymEig {
    /// Compute the top-`rank` largest-magnitude eigenpairs of $\frac{1}{2}(A + A^\top)$ via
    /// QR-stabilized randomized subspace iteration and Rayleigh–Ritz projection with automatic
    /// parallelism dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, `a`'s element count overflows `usize`, or
    /// `rank == 0 || rank > n`; [`Error::DimensionMismatch`] if `a` is not square;
    /// [`Error::NonFiniteInput`] if `a` contains `NaN` or infinite entries;
    /// [`Error::NumericalInstability`] if an eigenvalue overflows or underflows `f64`; or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn factor(
        a: MatRef<'_, f64>,
        rank: usize,
        oversampling: usize,
        n_power_iters: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::factor_with_par(a, rank, oversampling, n_power_iters, seed, Par::Auto)
    }

    /// Compute the top-`rank` largest-magnitude eigenpairs of $\frac{1}{2}(A + A^\top)$ using an
    /// explicit parallelism policy `par`. Guaranteed `0`-ULP identical across `Par::Seq`,
    /// `Par::Auto`, and `Par::Threads(k)`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    pub fn factor_with_par(
        a: MatRef<'_, f64>,
        rank: usize,
        oversampling: usize,
        n_power_iters: usize,
        seed: u64,
        par: Par,
    ) -> Result<Self> {
        let n = validate_symeig_dims("RandomizedSymEig::factor_with_par", a, rank)?;
        let ell = rank.saturating_add(oversampling).min(n);
        if ell == n {
            let _ = validate_and_scan_bounds("a", a)?;
            let eig = SymEig::factor_with_par(a, par)?;
            let mut order = Vec::new();
            resize(&mut order, n, 0)?;
            let mut eigenvalues = Vec::new();
            resize(&mut eigenvalues, rank, 0.0)?;
            let mut out = Self {
                eigenvalues,
                eigenvectors: Mat::try_zeros(n, rank)?,
                dim: n,
                rank,
            };
            select_top_from_full_symeig(&eig, rank, &mut order, &mut out);
            return Ok(out);
        }

        let mut buf = RandomizedSymEigBuffer::new();
        let mut ws = Workspace::new();
        let params = FactorParams {
            context: "RandomizedSymEig::factor_with_par",
            rank,
            n_power_iters,
            reusable: false,
        };
        let mut run = |p| {
            buf.compute(
                params,
                a,
                SketchSource::Seed { seed, oversampling },
                p,
                &mut ws,
            )
        };
        if should_batch_par(n, n, par) {
            par.with_batch(|batch| batch.run(run))?;
        } else {
            run(par)?;
        }
        Ok(buf.output)
    }

    /// Compute the top-`rank` largest-magnitude eigenpairs of $\frac{1}{2}(A + A^\top)$ from a
    /// caller-supplied sketch matrix `omega` of shape `a.nrows() x l` with `l >= rank`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`], plus [`Error::DimensionMismatch`] if
    /// `omega.nrows() != a.nrows()`, [`Error::InvalidInput`] if `omega.ncols() < rank` or
    /// `omega`'s element count overflows `usize`, and [`Error::NonFiniteInput`] if `omega`
    /// contains non-finite values.
    pub fn factor_with_omega(
        a: MatRef<'_, f64>,
        omega: MatRef<'_, f64>,
        rank: usize,
        n_power_iters: usize,
        par: Par,
    ) -> Result<Self> {
        let n = validate_symeig_dims("RandomizedSymEig::factor_with_omega", a, rank)?;
        if omega.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "RandomizedSymEig::factor_with_omega: omega rows must match a.nrows()"
                    .to_owned(),
                expected: n,
                actual: omega.nrows(),
            });
        }
        if omega.nrows().checked_mul(omega.ncols()).is_none() {
            return Err(Error::InvalidInput {
                detail: format!(
                    "RandomizedSymEig::factor_with_omega: omega dimensions {}x{} overflow usize",
                    omega.nrows(),
                    omega.ncols()
                ),
            });
        }
        if omega.ncols() < rank {
            return Err(Error::InvalidInput {
                detail: format!(
                    "RandomizedSymEig::factor_with_omega: omega.ncols() ({}) must be at least rank ({rank})",
                    omega.ncols()
                ),
            });
        }

        if omega.ncols() >= n {
            let _ = validate_and_scan_bounds("a", a)?;
            let _ = validate_and_scan_bounds("omega", omega)?;
            let eig = SymEig::factor_with_par(a, par)?;
            let mut order = Vec::new();
            resize(&mut order, n, 0)?;
            let mut eigenvalues = Vec::new();
            resize(&mut eigenvalues, rank, 0.0)?;
            let mut out = Self {
                eigenvalues,
                eigenvectors: Mat::try_zeros(n, rank)?,
                dim: n,
                rank,
            };
            select_top_from_full_symeig(&eig, rank, &mut order, &mut out);
            return Ok(out);
        }

        let mut buf = RandomizedSymEigBuffer::new();
        let mut ws = Workspace::new();
        let params = FactorParams {
            context: "RandomizedSymEig::factor_with_omega",
            rank,
            n_power_iters,
            reusable: false,
        };
        let mut run = |p| buf.compute(params, a, SketchSource::Omega(omega), p, &mut ws);
        if should_batch_par(n, n, par) {
            par.with_batch(|batch| batch.run(run))?;
        } else {
            run(par)?;
        }
        Ok(buf.output)
    }

    /// Compute the top-`rank` largest-magnitude eigenpairs of $\frac{1}{2}(A + A^\top)$ into
    /// reusable storage `out` and scratch `ws`, performing strictly `0` heap allocations after
    /// warm-up on identical `(dim, rank, oversampling, n_power_iters, par)` (including warm-up on
    /// a zero matrix).
    ///
    /// For zero-allocation parallel loops, enter [`Par::with_batch`] once outside the loop and
    /// pass the batch [`Execution`] token to every call, including warm-up.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`]. After an error `out` and `ws` remain valid for
    /// subsequent calls.
    #[allow(
        clippy::too_many_arguments,
        reason = "Public API signature fixed by specification with explicit factorization controls and reusable buffers."
    )]
    pub fn factor_into<'a, 'exec>(
        a: MatRef<'_, f64>,
        rank: usize,
        oversampling: usize,
        n_power_iters: usize,
        seed: u64,
        par: impl Into<Execution<'exec>>,
        out: &'a mut RandomizedSymEigBuffer,
        ws: &mut Workspace,
    ) -> Result<&'a Self> {
        let params = FactorParams {
            context: "RandomizedSymEig::factor_into",
            rank,
            n_power_iters,
            reusable: true,
        };
        par.into()
            .run(|p| out.compute(params, a, SketchSource::Seed { seed, oversampling }, p, ws))?;
        Ok(&out.output)
    }

    /// Leading `rank` eigenvalues ordered by non-increasing magnitude
    /// ($|\lambda_0| \ge |\lambda_1| \ge \dots \ge |\lambda_{k-1}|$, with $+\lambda$ before
    /// $-\lambda$ on equal-magnitude ties).
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Corresponding `dim x rank` orthonormal eigenvector matrix $V$ ($V^\top V = I_k$).
    #[inline]
    #[must_use]
    pub fn eigenvectors(&self) -> MatRef<'_, f64> {
        self.eigenvectors.as_ref()
    }

    /// Target truncation rank $k$.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Matrix order $n$ of the input square matrix.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace, frobenius_norm};

    use super::{RandomizedSymEig, RandomizedSymEigBuffer};
    use crate::{SymEig, UnpivotedQr};

    fn symmetric_with_spectrum(evals: &[f64]) -> Mat<f64> {
        let n = evals.len();
        let raw = Mat::from_fn(n, n, |i, j| {
            ((i * 7 + j * 11 + 1) as f64).sin() + if i == j { 2.5 } else { 0.0 }
        });
        let qr = UnpivotedQr::factor(raw.as_ref()).unwrap();
        let q = qr.q_cols(0..n).unwrap();
        let mut qd = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                qd[(i, j)] = q[(i, j)] * evals[j];
            }
        }
        let mut a = gemm(qd.as_ref(), q.as_ref().transpose(), Par::Seq).unwrap();
        for j in 0..n {
            for i in (j + 1)..n {
                let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
                a[(i, j)] = avg;
                a[(j, i)] = avg;
            }
        }
        a
    }

    fn orth_err(v: MatRef<'_, f64>) -> f64 {
        let k = v.ncols();
        let mut vtv = gemm(v.transpose(), v, Par::Seq).unwrap();
        for i in 0..k {
            vtv[(i, i)] -= 1.0;
        }
        frobenius_norm(vtv.as_ref()).unwrap()
    }

    fn eigenpair_residual(a: MatRef<'_, f64>, eig: &RandomizedSymEig) -> f64 {
        let av = gemm(a, eig.eigenvectors(), Par::Seq).unwrap();
        let (n, k) = eig.eigenvectors().shape();
        let diff = Mat::from_fn(n, k, |i, j| {
            av[(i, j)] - eig.eigenvalues()[j] * eig.eigenvectors()[(i, j)]
        });
        frobenius_norm(diff.as_ref()).unwrap()
    }

    #[test]
    fn symmetric_indefinite_ordering_and_tie_breaking() {
        let mut spec = vec![12.0, -9.0, 5.0, -5.0, 2.0, -0.5];
        spec.resize(36, 0.0);
        let a = symmetric_with_spectrum(&spec);

        let eig = RandomizedSymEig::factor(a.as_ref(), 4, 8, 2, 42).unwrap();
        assert_eq!(eig.dim(), 36);
        assert_eq!(eig.rank(), 4);
        assert!(orth_err(eig.eigenvectors()) <= 1e-13);

        let expected = [12.0, -9.0, 5.0, -5.0];
        for (i, &want) in expected.iter().enumerate() {
            assert!(
                (eig.eigenvalues()[i] - want).abs() <= 1e-11,
                "i={i}: got {}, want {want}",
                eig.eigenvalues()[i]
            );
        }
        assert!(eigenpair_residual(a.as_ref(), &eig) <= 1e-11 * 12.0);

        // Exact tie-breaking on diagonal with exact +/-5.0.
        let mut diag_mat = Mat::<f64>::zeros(12, 12);
        diag_mat[(0, 0)] = -5.0;
        diag_mat[(1, 1)] = 5.0;
        diag_mat[(2, 2)] = -9.0;
        diag_mat[(3, 3)] = 12.0;
        let full =
            RandomizedSymEig::factor_with_par(diag_mat.as_ref(), 4, 8, 0, 1, Par::Seq).unwrap();
        assert_eq!(full.eigenvalues(), &[12.0, -9.0, 5.0, -5.0]);
    }

    #[test]
    fn asymmetric_input_matches_explicit_symmetric_part() {
        let n = 40;
        let mut spec = vec![15.0, -11.0, 6.0, -3.0, 1.0];
        spec.resize(n, 0.0);
        let a_sym = symmetric_with_spectrum(&spec);
        let a_asym = Mat::from_fn(n, n, |i, j| {
            let skew = if i < j {
                0.7 * ((i + j) as f64).sin()
            } else if i > j {
                -0.7 * ((i + j) as f64).sin()
            } else {
                0.0
            };
            a_sym[(i, j)] + skew
        });

        let r_sym =
            RandomizedSymEig::factor_with_par(a_sym.as_ref(), 4, 8, 2, 77, Par::Seq).unwrap();
        let r_asym =
            RandomizedSymEig::factor_with_par(a_asym.as_ref(), 4, 8, 2, 77, Par::Seq).unwrap();
        for i in 0..4 {
            assert!(
                (r_sym.eigenvalues()[i] - r_asym.eigenvalues()[i]).abs() <= 1e-12,
                "asymmetric mismatch at {i}: {} vs {}",
                r_sym.eigenvalues()[i],
                r_asym.eigenvalues()[i]
            );
        }
        assert!(eigenpair_residual(a_sym.as_ref(), &r_asym) <= 1e-11 * 15.0);
    }

    #[test]
    fn full_rank_short_circuit_custom_omega_zero_and_extreme_scales() {
        let mut spec = vec![10.0, -7.0, 3.0, -1.5, 0.2];
        spec.resize(24, 0.0);
        let a = symmetric_with_spectrum(&spec);
        let exact = SymEig::factor(a.as_ref()).unwrap();

        let full = RandomizedSymEig::factor_with_par(a.as_ref(), 4, 20, 1, 5, Par::Seq).unwrap();
        let mut exact_sorted = exact.eigenvalues().to_vec();
        exact_sorted.sort_by(|x, y| y.abs().total_cmp(&x.abs()).then_with(|| y.total_cmp(x)));
        for (&got, &want) in full.eigenvalues().iter().zip(&exact_sorted) {
            assert_eq!(got.to_bits(), want.to_bits());
        }

        let omega = Mat::from_fn(24, 10, |i, j| ((i * 5 + j * 3 + 1) as f64).cos());
        let custom =
            RandomizedSymEig::factor_with_omega(a.as_ref(), omega.as_ref(), 4, 2, Par::Seq)
                .unwrap();
        assert!(orth_err(custom.eigenvectors()) <= 1e-13);
        for (&got, &want) in custom.eigenvalues().iter().zip(&exact_sorted) {
            assert!((got - want).abs() <= 1e-10);
        }

        let zero = Mat::<f64>::zeros(32, 32);
        let mut buf = RandomizedSymEigBuffer::new();
        let mut ws = Workspace::new();
        let rz =
            RandomizedSymEig::factor_into(zero.as_ref(), 4, 6, 1, 19, Par::Seq, &mut buf, &mut ws)
                .unwrap();
        assert_eq!(rz.eigenvalues(), &[0.0; 4]);
        assert!(orth_err(rz.eigenvectors()) <= 1e-14);

        // Extreme scales: normal 1e-300 / 1e300 and subnormal 2^-1050.
        let ref_eig = RandomizedSymEig::factor_with_par(a.as_ref(), 3, 6, 2, 31, Par::Seq).unwrap();
        for scale in [1e-300_f64, 1e300] {
            let scaled = Mat::from_fn(24, 24, |i, j| a[(i, j)] * scale);
            let got =
                RandomizedSymEig::factor_with_par(scaled.as_ref(), 3, 6, 2, 31, Par::Seq).unwrap();
            assert!(orth_err(got.eigenvectors()) <= 1e-13);
            for i in 0..3 {
                let want = ref_eig.eigenvalues()[i] * scale;
                assert!(
                    ((got.eigenvalues()[i] - want) / want).abs() <= 1e-11,
                    "scale={scale:e}, i={i}: got={:e}, want={want:e}",
                    got.eigenvalues()[i]
                );
            }
        }
        let sub_scale = crate::scale_by_pow2_exp(1.0, -1050);
        let sub_scaled = Mat::from_fn(24, 24, |i, j| a[(i, j)] * sub_scale);
        let sub_upscaled = Mat::from_fn(24, 24, |i, j| {
            crate::scale_by_pow2_exp(sub_scaled[(i, j)], 1050)
        });
        let sub_exact = SymEig::factor(sub_upscaled.as_ref()).unwrap();
        let mut sub_want = sub_exact.eigenvalues().to_vec();
        sub_want.sort_by(|x, y| y.abs().total_cmp(&x.abs()).then_with(|| y.total_cmp(x)));
        let sub_got =
            RandomizedSymEig::factor_with_par(sub_scaled.as_ref(), 3, 6, 2, 31, Par::Seq).unwrap();
        assert!(orth_err(sub_got.eigenvectors()) <= 1e-13);
        let sub_tol = 4.0 * f64::from_bits(1);
        for (&got_ev, &want_up) in sub_got.eigenvalues().iter().zip(&sub_want) {
            let want_ev = crate::scale_by_pow2_exp(want_up, -1050);
            assert!(
                (got_ev - want_ev).abs() <= sub_tol || ((got_ev - want_ev) / want_ev).abs() <= 1e-8,
                "subnormal scale={sub_scale:e}: got={got_ev:e}, want={want_ev:e}"
            );
        }

        // Skew-symmetric matrix has zero symmetric part -> exact zeros + orthonormal basis.
        let skew = Mat::from_fn(20, 20, |i, j| {
            if i < j {
                3.0
            } else if i > j {
                -3.0
            } else {
                0.0
            }
        });
        let r_skew =
            RandomizedSymEig::factor_with_par(skew.as_ref(), 3, 4, 1, 7, Par::Seq).unwrap();
        assert_eq!(r_skew.eigenvalues(), &[0.0; 3]);
        assert!(orth_err(r_skew.eigenvectors()) <= 1e-14);

        // Eigenvalue exceeding f64::MAX must fail closed with NumericalInstability.
        let huge = Mat::from_fn(20, 20, |_, _| 1e308);
        assert!(matches!(
            RandomizedSymEig::factor_with_par(huge.as_ref(), 2, 4, 1, 7, Par::Seq),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn seq_par_determinism_and_error_validation() {
        let mut spec = vec![14.0, -10.0, 6.0, -4.0, 1.5, -0.5];
        spec.resize(64, 0.0);
        let a = symmetric_with_spectrum(&spec);
        let a_rm = a.to_row_major();

        let e1 = RandomizedSymEig::factor_with_par(a.as_ref(), 5, 7, 2, 55, Par::Seq).unwrap();
        let e4 =
            RandomizedSymEig::factor_with_par(a.as_ref(), 5, 7, 2, 55, Par::Threads(4)).unwrap();
        let erm =
            RandomizedSymEig::factor_with_par(a_rm.as_ref(), 5, 7, 2, 55, Par::Threads(4)).unwrap();

        for i in 0..5 {
            assert_eq!(e1.eigenvalues()[i].to_bits(), e4.eigenvalues()[i].to_bits());
            assert_eq!(
                e1.eigenvalues()[i].to_bits(),
                erm.eigenvalues()[i].to_bits()
            );
            for r in 0..64 {
                assert_eq!(
                    e1.eigenvectors()[(r, i)].to_bits(),
                    e4.eigenvectors()[(r, i)].to_bits()
                );
            }
        }

        let empty = Mat::<f64>::zeros(0, 0);
        assert!(matches!(
            RandomizedSymEig::factor(empty.as_ref(), 1, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));
        let rect = Mat::<f64>::zeros(8, 6);
        assert!(matches!(
            RandomizedSymEig::factor(rect.as_ref(), 2, 2, 0, 1),
            Err(Error::DimensionMismatch {
                expected: 8,
                actual: 6,
                ..
            })
        ));
        assert!(matches!(
            RandomizedSymEig::factor(a.as_ref(), 0, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            RandomizedSymEig::factor(a.as_ref(), 65, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));

        let mut bad = a.clone();
        bad[(2, 5)] = f64::NAN;
        assert_eq!(
            RandomizedSymEig::factor(bad.as_ref(), 3, 2, 0, 1).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 5 * 64 + 2,
            }
        );

        let wrong_omega = Mat::<f64>::zeros(63, 8);
        assert!(matches!(
            RandomizedSymEig::factor_with_omega(a.as_ref(), wrong_omega.as_ref(), 4, 0, Par::Seq),
            Err(Error::DimensionMismatch {
                expected: 64,
                actual: 63,
                ..
            })
        ));
        let narrow_omega = Mat::<f64>::zeros(64, 3);
        assert!(matches!(
            RandomizedSymEig::factor_with_omega(a.as_ref(), narrow_omega.as_ref(), 4, 0, Par::Seq),
            Err(Error::InvalidInput { .. })
        ));
    }
}
