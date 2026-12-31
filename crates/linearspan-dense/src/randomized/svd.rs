//! Truncated randomized Singular Value Decomposition ([`RandomizedSvd`]) and reusable buffer
//! ([`RandomizedSvdBuffer`]) via QR-stabilized subspace iteration.

use linearspan_blas::{blas3::gemm_workspace_bytes, gemm_into};
use linearspan_core::{Error, Execution, Mat, MatMut, MatRef, Par, Result, Workspace};

use super::{
    copy_scaled_omega, fill_identity_basis, prng, scale_by_pow2_i64, should_batch_par,
    strip_gemm_scaled_into, strip_gemm_workspace_bytes, validate_and_scan_bounds,
};
use crate::qr::{UnpivotedQr, UnpivotedQrBuffer};
use crate::reuse::{resize, resize_mat};
use crate::svd::{ThinSvd, ThinSvdBuffer};
use crate::{centered_spectrum_shift, ilog2_floor_pos};

/// Truncated rank-`k` singular value decomposition $A \approx U \Sigma V^\top$ computed via
/// QR-stabilized randomized subspace iteration.
///
/// For an $m \times n$ real matrix $A$ and target `1 <= rank <= min(m, n)`:
/// - `u()` has shape $m \times k$ with orthonormal columns ($U^\top U = I_k$),
/// - `v()` has shape $n \times k$ with orthonormal columns ($V^\top V = I_k$),
/// - `singular_values()` has length $k$ in non-increasing order
///   ($\sigma_0 \ge \sigma_1 \ge \dots \ge \sigma_{k-1} \ge 0$).
#[derive(Debug, Clone)]
pub struct RandomizedSvd {
    pub(super) u: Mat<f64>,
    pub(super) v: Mat<f64>,
    pub(super) s: Vec<f64>,
    pub(super) nrows: usize,
    pub(super) ncols: usize,
    pub(super) rank: usize,
}

/// Reusable factor and scratch storage for zero-allocation [`RandomizedSvd::factor_into`] loops.
pub struct RandomizedSvdBuffer {
    pub(super) output: RandomizedSvd,
    y_mat: Mat<f64>,
    q_mat: Mat<f64>,
    z_mat: Mat<f64>,
    q_tilde_mat: Mat<f64>,
    b_mat: Mat<f64>,
    qr_tall_buf: UnpivotedQrBuffer,
    qr_short_buf: UnpivotedQrBuffer,
    small_svd_buf: ThinSvdBuffer,
}

impl RandomizedSvdBuffer {
    /// Creates an empty reusable buffer with zero initial heap allocations.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for RandomizedSvdBuffer {
    fn default() -> Self {
        Self {
            output: RandomizedSvd {
                u: Mat::default(),
                v: Mat::default(),
                s: Vec::new(),
                nrows: 0,
                ncols: 0,
                rank: 0,
            },
            y_mat: Mat::default(),
            q_mat: Mat::default(),
            z_mat: Mat::default(),
            q_tilde_mat: Mat::default(),
            b_mat: Mat::default(),
            qr_tall_buf: UnpivotedQrBuffer::new(),
            qr_short_buf: UnpivotedQrBuffer::new(),
            small_svd_buf: ThinSvdBuffer::new(),
        }
    }
}

impl core::fmt::Debug for RandomizedSvdBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RandomizedSvdBuffer")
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

fn validate_svd_dims(context: &str, a: MatRef<'_, f64>, rank: usize) -> Result<(usize, usize)> {
    let (m, n) = a.shape();
    if a.is_empty() {
        return Err(Error::InvalidInput {
            detail: format!("{context}: matrix must be non-empty, got {m}x{n}"),
        });
    }
    if m.checked_mul(n).is_none() {
        return Err(Error::InvalidInput {
            detail: format!("{context}: matrix dimensions {m}x{n} overflow usize"),
        });
    }
    let min_dim = m.min(n);
    if rank == 0 || rank > min_dim {
        return Err(Error::InvalidInput {
            detail: format!("{context}: rank must satisfy 1 <= rank <= {min_dim}, got {rank}"),
        });
    }
    Ok((m, n))
}

#[inline]
fn apply_scaled_op(
    op_a: MatRef<'_, f64>,
    shift: i32,
    x: MatRef<'_, f64>,
    out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    if shift == 0 {
        gemm_into(0.0, out, 1.0, op_a, x, par, ws)
    } else {
        strip_gemm_scaled_into(op_a, shift, x, out, par, ws)
    }
}

fn truncate_thin_svd_into(svd: &ThinSvd, rank: usize, out: &mut RandomizedSvd) -> Result<()> {
    out.u.as_mut().copy_from(svd.u().subcols(0, rank)?)?;
    out.v.as_mut().copy_from(svd.v().subcols(0, rank)?)?;
    for (dst, &sv) in out.s[..rank].iter_mut().zip(&svd.singular_values()[..rank]) {
        *dst = if sv == 0.0 { 0.0 } else { sv };
    }
    Ok(())
}

impl RandomizedSvdBuffer {
    fn preallocate_subspace_ws(
        m_t: usize,
        n_t: usize,
        ell: usize,
        rank: usize,
        n_power_iters: usize,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let mut peak = gemm_workspace_bytes(m_t, ell, n_t, par)?;
        if n_power_iters > 0 {
            peak = peak.max(gemm_workspace_bytes(n_t, ell, m_t, par)?);
        }
        peak = peak
            .max(gemm_workspace_bytes(ell, n_t, m_t, par)?)
            .max(gemm_workspace_bytes(m_t, rank, ell, par)?)
            .max(strip_gemm_workspace_bytes(m_t, ell, n_t, par)?)
            .max(strip_gemm_workspace_bytes(n_t, ell, m_t, par)?);
        ws.preallocate(peak)
    }

    fn warm_subspace_zero(
        &mut self,
        ell: usize,
        n_power_iters: usize,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.y_mat.as_mut().fill(0.0);
        let qr_tall =
            UnpivotedQr::factor_into(self.y_mat.as_ref(), par, &mut self.qr_tall_buf, ws)?;
        ws.preallocate(qr_tall.q_cols_workspace_bytes(ell)?)?;
        if n_power_iters > 0 {
            self.z_mat.as_mut().fill(0.0);
            let qr_short =
                UnpivotedQr::factor_into(self.z_mat.as_ref(), par, &mut self.qr_short_buf, ws)?;
            ws.preallocate(qr_short.q_cols_workspace_bytes(ell)?)?;
        }
        self.b_mat.as_mut().fill(0.0);
        let _ = ThinSvd::factor_thin_into(self.b_mat.as_ref(), par, &mut self.small_svd_buf, ws)?;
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
        let (m, n) = validate_svd_dims(context, a, rank)?;
        let min_dim = m.min(n);

        if let SketchSource::Omega(omega) = source {
            if omega.nrows() != n {
                return Err(Error::DimensionMismatch {
                    context: format!("{context}: omega rows must match a.ncols()"),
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

        let (min_nz, max_abs) = validate_and_scan_bounds("a", a)?;
        let omega_eff = match source {
            SketchSource::Seed { .. } => None,
            SketchSource::Omega(omega) => {
                let _ = validate_and_scan_bounds("omega", omega)?;
                Some(omega.subcols(0, omega.ncols().min(min_dim))?)
            }
        };

        let ell = match source {
            SketchSource::Seed { oversampling, .. } => {
                rank.saturating_add(oversampling).min(min_dim)
            }
            SketchSource::Omega(omega) => omega.ncols().min(min_dim),
        };

        resize_mat(&mut self.output.u, m, rank)?;
        resize_mat(&mut self.output.v, n, rank)?;
        resize(&mut self.output.s, rank, 0.0)?;
        self.output.nrows = m;
        self.output.ncols = n;
        self.output.rank = rank;

        if ell == min_dim {
            let svd = ThinSvd::factor_thin_into(a, par, &mut self.small_svd_buf, ws)?;
            return truncate_thin_svd_into(svd, rank, &mut self.output);
        }

        let transposed = matches!(source, SketchSource::Seed { .. }) && m < n;
        let (m_t, n_t, op_a) = if transposed {
            (n, m, a.transpose())
        } else {
            (m, n, a)
        };

        resize_mat(&mut self.y_mat, m_t, ell)?;
        resize_mat(&mut self.q_mat, m_t, ell)?;
        resize_mat(&mut self.z_mat, n_t, ell)?;
        resize_mat(&mut self.b_mat, ell, n_t)?;
        if n_power_iters > 0 {
            resize_mat(&mut self.q_tilde_mat, n_t, ell)?;
        }
        if reusable {
            Self::preallocate_subspace_ws(m_t, n_t, ell, rank, n_power_iters, par, ws)?;
        }

        if max_abs == 0.0 {
            if reusable {
                self.warm_subspace_zero(ell, n_power_iters, par, ws)?;
            }
            self.output.s.fill(0.0);
            fill_identity_basis(self.output.u.as_mut());
            fill_identity_basis(self.output.v.as_mut());
            return Ok(());
        }

        let shift = centered_spectrum_shift(ilog2_floor_pos(min_nz), ilog2_floor_pos(max_abs));

        match source {
            SketchSource::Seed { seed, .. } => {
                prng::fill_standard_normal_mat(self.z_mat.as_mut(), seed, par);
                apply_scaled_op(
                    op_a,
                    shift,
                    self.z_mat.as_ref(),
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
                        apply_scaled_op(op_a, shift, omega_sub, self.y_mat.as_mut(), par, ws)?;
                    } else {
                        copy_scaled_omega(omega_sub, om_shift, self.z_mat.as_mut());
                        apply_scaled_op(
                            op_a,
                            shift,
                            self.z_mat.as_ref(),
                            self.y_mat.as_mut(),
                            par,
                            ws,
                        )?;
                    }
                }
            }
        }

        let qr_tall =
            UnpivotedQr::factor_into(self.y_mat.as_ref(), par, &mut self.qr_tall_buf, ws)?;
        if reusable {
            ws.preallocate(qr_tall.q_cols_workspace_bytes(ell)?)?;
        }
        qr_tall.q_cols_into(0..ell, self.q_mat.as_mut(), ws)?;

        for _ in 0..n_power_iters {
            apply_scaled_op(
                op_a.transpose(),
                shift,
                self.q_mat.as_ref(),
                self.z_mat.as_mut(),
                par,
                ws,
            )?;
            let qr_short =
                UnpivotedQr::factor_into(self.z_mat.as_ref(), par, &mut self.qr_short_buf, ws)?;
            if reusable {
                ws.preallocate(qr_short.q_cols_workspace_bytes(ell)?)?;
            }
            qr_short.q_cols_into(0..ell, self.q_tilde_mat.as_mut(), ws)?;

            apply_scaled_op(
                op_a,
                shift,
                self.q_tilde_mat.as_ref(),
                self.y_mat.as_mut(),
                par,
                ws,
            )?;
            let qr_tall =
                UnpivotedQr::factor_into(self.y_mat.as_ref(), par, &mut self.qr_tall_buf, ws)?;
            qr_tall.q_cols_into(0..ell, self.q_mat.as_mut(), ws)?;
        }

        if shift == 0 {
            gemm_into(
                0.0,
                self.b_mat.as_mut(),
                1.0,
                self.q_mat.as_ref().transpose(),
                op_a,
                par,
                ws,
            )?;
        } else {
            strip_gemm_scaled_into(
                op_a.transpose(),
                shift,
                self.q_mat.as_ref(),
                self.z_mat.as_mut(),
                par,
                ws,
            )?;
            self.b_mat
                .as_mut()
                .copy_from(self.z_mat.as_ref().transpose())?;
        }

        let small_svd =
            ThinSvd::factor_thin_into(self.b_mat.as_ref(), par, &mut self.small_svd_buf, ws)?;
        let scaled_s = small_svd.singular_values();
        for (i, dst) in self.output.s[..rank].iter_mut().enumerate() {
            let sv_scaled = scaled_s[i];
            let sv = scale_by_pow2_i64(sv_scaled, -i64::from(shift));
            if !sv.is_finite() || (i == 0 && shift > 0 && sv_scaled > 0.0 && sv == 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "{context}: singular value {i} left finite representable f64 range"
                    ),
                });
            }
            *dst = if sv == 0.0 { 0.0 } else { sv };
        }

        let u_b_top = small_svd.u().subcols(0, rank)?;
        let v_b_top = small_svd.v().subcols(0, rank)?;
        if transposed {
            gemm_into(
                0.0,
                self.output.v.as_mut(),
                1.0,
                self.q_mat.as_ref(),
                u_b_top,
                par,
                ws,
            )?;
            self.output.u.as_mut().copy_from(v_b_top)?;
        } else {
            gemm_into(
                0.0,
                self.output.u.as_mut(),
                1.0,
                self.q_mat.as_ref(),
                u_b_top,
                par,
                ws,
            )?;
            self.output.v.as_mut().copy_from(v_b_top)?;
        }

        Ok(())
    }
}

impl RandomizedSvd {
    /// Compute a rank-`rank` randomized SVD approximation $A \approx U \Sigma V^\top$ with
    /// automatic parallelism dispatch.
    ///
    /// Uses sketch width $\ell = \min(\text{rank} + \text{oversampling}, \min(m, n))$,
    /// `n_power_iters` QR-stabilized subspace iterations, and a deterministic counter-based
    /// standard normal sketch seeded by `seed`. When $\ell = \min(m, n)$, delegates directly to
    /// exact [`ThinSvd`] and truncates to the leading `rank` singular triplets.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, `a`'s element count overflows `usize`, or
    /// `rank == 0 || rank > min(m, n)`; [`Error::NonFiniteInput`] if `a` contains `NaN` or
    /// infinite entries; [`Error::NumericalInstability`] if a singular value overflows or
    /// underflows `f64`; or [`Error::AllocationFailed`] on allocation failure.
    pub fn factor(
        a: MatRef<'_, f64>,
        rank: usize,
        oversampling: usize,
        n_power_iters: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::factor_with_par(a, rank, oversampling, n_power_iters, seed, Par::Auto)
    }

    /// Compute a rank-`rank` randomized SVD approximation using an explicit parallelism policy
    /// `par`. Guaranteed `0`-ULP identical across `Par::Seq`, `Par::Auto`, and `Par::Threads(k)`.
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
        let (m, n) = validate_svd_dims("RandomizedSvd::factor_with_par", a, rank)?;
        let min_dim = m.min(n);
        let ell = rank.saturating_add(oversampling).min(min_dim);
        if ell == min_dim {
            let _ = validate_and_scan_bounds("a", a)?;
            let svd = ThinSvd::factor_thin_with_par(a, par)?;
            let mut s = Vec::new();
            resize(&mut s, rank, 0.0)?;
            let mut out = Self {
                u: Mat::try_zeros(m, rank)?,
                v: Mat::try_zeros(n, rank)?,
                s,
                nrows: m,
                ncols: n,
                rank,
            };
            truncate_thin_svd_into(&svd, rank, &mut out)?;
            return Ok(out);
        }

        let mut buf = RandomizedSvdBuffer::new();
        let mut ws = Workspace::new();
        let params = FactorParams {
            context: "RandomizedSvd::factor_with_par",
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
        if should_batch_par(m, n, par) {
            par.with_batch(|batch| batch.run(run))?;
        } else {
            run(par)?;
        }
        Ok(buf.output)
    }

    /// Compute a rank-`rank` randomized SVD approximation from a caller-supplied sketch matrix
    /// `omega` of shape `a.ncols() x l` with `l >= rank`.
    ///
    /// Forms the range sketch $Y = A \Omega$ directly using the supplied `omega` (capped to its
    /// leading $\min(\ell, \min(m, n))$ columns when `omega.ncols() > min(m, n)`).
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`], plus [`Error::DimensionMismatch`] if
    /// `omega.nrows() != a.ncols()`, [`Error::InvalidInput`] if `omega.ncols() < rank` or
    /// `omega`'s element count overflows `usize`, and [`Error::NonFiniteInput`] if `omega`
    /// contains non-finite values.
    pub fn factor_with_omega(
        a: MatRef<'_, f64>,
        omega: MatRef<'_, f64>,
        rank: usize,
        n_power_iters: usize,
        par: Par,
    ) -> Result<Self> {
        let (m, n) = validate_svd_dims("RandomizedSvd::factor_with_omega", a, rank)?;
        if omega.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "RandomizedSvd::factor_with_omega: omega rows must match a.ncols()"
                    .to_owned(),
                expected: n,
                actual: omega.nrows(),
            });
        }
        if omega.nrows().checked_mul(omega.ncols()).is_none() {
            return Err(Error::InvalidInput {
                detail: format!(
                    "RandomizedSvd::factor_with_omega: omega dimensions {}x{} overflow usize",
                    omega.nrows(),
                    omega.ncols()
                ),
            });
        }
        if omega.ncols() < rank {
            return Err(Error::InvalidInput {
                detail: format!(
                    "RandomizedSvd::factor_with_omega: omega.ncols() ({}) must be at least rank ({rank})",
                    omega.ncols()
                ),
            });
        }

        let min_dim = m.min(n);
        if omega.ncols() >= min_dim {
            let _ = validate_and_scan_bounds("a", a)?;
            let _ = validate_and_scan_bounds("omega", omega)?;
            let svd = ThinSvd::factor_thin_with_par(a, par)?;
            let mut s = Vec::new();
            resize(&mut s, rank, 0.0)?;
            let mut out = Self {
                u: Mat::try_zeros(m, rank)?,
                v: Mat::try_zeros(n, rank)?,
                s,
                nrows: m,
                ncols: n,
                rank,
            };
            truncate_thin_svd_into(&svd, rank, &mut out)?;
            return Ok(out);
        }

        let mut buf = RandomizedSvdBuffer::new();
        let mut ws = Workspace::new();
        let params = FactorParams {
            context: "RandomizedSvd::factor_with_omega",
            rank,
            n_power_iters,
            reusable: false,
        };
        let mut run = |p| buf.compute(params, a, SketchSource::Omega(omega), p, &mut ws);
        if should_batch_par(m, n, par) {
            par.with_batch(|batch| batch.run(run))?;
        } else {
            run(par)?;
        }
        Ok(buf.output)
    }

    /// Compute a rank-`rank` randomized SVD approximation into reusable storage `out` and scratch
    /// `ws`, performing strictly `0` heap allocations after warm-up on identical `(shape, rank,
    /// oversampling, n_power_iters, par)` (including warm-up on a zero matrix).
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
        out: &'a mut RandomizedSvdBuffer,
        ws: &mut Workspace,
    ) -> Result<&'a Self> {
        let params = FactorParams {
            context: "RandomizedSvd::factor_into",
            rank,
            n_power_iters,
            reusable: true,
        };
        par.into()
            .run(|p| out.compute(params, a, SketchSource::Seed { seed, oversampling }, p, ws))?;
        Ok(&out.output)
    }

    /// Leading `m x rank` orthonormal left singular vector matrix $U$.
    #[inline]
    #[must_use]
    pub fn u(&self) -> MatRef<'_, f64> {
        self.u.as_ref()
    }

    /// Leading `n x rank` orthonormal right singular vector matrix $V$.
    #[inline]
    #[must_use]
    pub fn v(&self) -> MatRef<'_, f64> {
        self.v.as_ref()
    }

    /// Leading `rank` non-negative singular values in non-increasing order.
    #[inline]
    #[must_use]
    pub fn singular_values(&self) -> &[f64] {
        &self.s
    }

    /// Target truncation rank $k$.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Number of rows $m$ of the input matrix.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns $n$ of the input matrix.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace, frobenius_norm};

    use super::{RandomizedSvd, RandomizedSvdBuffer};
    use crate::ThinSvd;

    fn low_rank_plus_decay(m: usize, n: usize, true_rank: usize, noise_scale: f64) -> Mat<f64> {
        let mut a = Mat::<f64>::zeros(m, n);
        for r in 0..true_rank {
            let sigma = 10.0_f64 * 0.6_f64.powi(r as i32);
            for j in 0..n {
                let vj = ((j + 1) as f64 * (r + 1) as f64 * 0.13).cos();
                for i in 0..m {
                    let ui = ((i + 1) as f64 * (r + 1) as f64 * 0.17).sin();
                    a[(i, j)] += sigma * ui * vj;
                }
            }
        }
        if noise_scale > 0.0 {
            for j in 0..n {
                for i in 0..m {
                    a[(i, j)] += noise_scale * (((i * 7 + j * 13) % 29) as f64 - 14.0);
                }
            }
        }
        a
    }

    fn reconstruct_svd(svd: &RandomizedSvd) -> Mat<f64> {
        let (m, k) = svd.u().shape();
        let mut us = Mat::<f64>::zeros(m, k);
        for j in 0..k {
            let sj = svd.singular_values()[j];
            for i in 0..m {
                us[(i, j)] = svd.u()[(i, j)] * sj;
            }
        }
        gemm(us.as_ref(), svd.v().transpose(), Par::Seq).unwrap()
    }

    fn orth_err(q: MatRef<'_, f64>) -> f64 {
        let k = q.ncols();
        let mut qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
        for i in 0..k {
            qtq[(i, i)] -= 1.0;
        }
        frobenius_norm(qtq.as_ref()).unwrap()
    }

    #[test]
    fn tall_square_and_wide_accuracy_and_orthonormality() {
        for &(m, n, rank) in &[(96, 36, 6), (48, 48, 5), (36, 96, 6)] {
            let a = low_rank_plus_decay(m, n, rank, 1e-4);
            let exact = ThinSvd::factor_thin(a.as_ref()).unwrap();
            let opt_tail_sq: f64 = exact.singular_values()[rank..].iter().map(|&s| s * s).sum();
            let opt_err = opt_tail_sq.sqrt();
            let norm_a = frobenius_norm(a.as_ref()).unwrap();

            let rsvd = RandomizedSvd::factor(a.as_ref(), rank, 8, 2, 42).unwrap();
            assert_eq!(rsvd.nrows(), m);
            assert_eq!(rsvd.ncols(), n);
            assert_eq!(rsvd.rank(), rank);
            assert_eq!(rsvd.u().shape(), (m, rank));
            assert_eq!(rsvd.v().shape(), (n, rank));
            assert!(orth_err(rsvd.u()) <= 1e-13);
            assert!(orth_err(rsvd.v()) <= 1e-13);
            for i in 1..rank {
                assert!(rsvd.singular_values()[i - 1] >= rsvd.singular_values()[i]);
                assert!(rsvd.singular_values()[i] >= 0.0);
            }

            let approx = reconstruct_svd(&rsvd);
            let diff = Mat::from_fn(m, n, |i, j| a[(i, j)] - approx[(i, j)]);
            let err = frobenius_norm(diff.as_ref()).unwrap();
            assert!(
                err <= 1.05 * opt_err + 1e-12 * norm_a,
                "shape {m}x{n}: err={err:e}, opt={opt_err:e}, norm_a={norm_a:e}"
            );
        }
    }

    #[test]
    fn full_rank_short_circuit_and_custom_omega() {
        let a = low_rank_plus_decay(30, 20, 5, 1e-3);
        let exact = ThinSvd::factor_thin(a.as_ref()).unwrap();

        let full = RandomizedSvd::factor_with_par(a.as_ref(), 6, 14, 1, 7, Par::Seq).unwrap();
        for i in 0..6 {
            assert_eq!(
                full.singular_values()[i].to_bits(),
                exact.singular_values()[i].to_bits()
            );
        }

        let omega = Mat::from_fn(20, 10, |i, j| ((i * 5 + j * 3 + 1) as f64).sin());
        let custom =
            RandomizedSvd::factor_with_omega(a.as_ref(), omega.as_ref(), 5, 2, Par::Seq).unwrap();
        assert!(orth_err(custom.u()) <= 1e-13);
        assert!(orth_err(custom.v()) <= 1e-13);
        for i in 0..5 {
            assert!(
                (custom.singular_values()[i] - exact.singular_values()[i]).abs()
                    <= 1e-8 * exact.singular_values()[0]
            );
        }

        // omega.ncols() > min(m, n) caps to exact ThinSvd short-circuit.
        let wide_omega = Mat::from_fn(20, 25, |i, j| ((i + j + 1) as f64).cos());
        let capped =
            RandomizedSvd::factor_with_omega(a.as_ref(), wide_omega.as_ref(), 4, 0, Par::Seq)
                .unwrap();
        for i in 0..4 {
            assert_eq!(
                capped.singular_values()[i].to_bits(),
                exact.singular_values()[i].to_bits()
            );
        }
    }

    #[test]
    fn zero_rank_deficient_and_extreme_scales() {
        let zero = Mat::<f64>::zeros(40, 24);
        let mut buf = RandomizedSvdBuffer::new();
        let mut ws = Workspace::new();
        let rz =
            RandomizedSvd::factor_into(zero.as_ref(), 5, 4, 1, 11, Par::Seq, &mut buf, &mut ws)
                .unwrap();
        assert_eq!(rz.singular_values(), &[0.0; 5]);
        assert!(orth_err(rz.u()) <= 1e-14);
        assert!(orth_err(rz.v()) <= 1e-14);

        let rank2 = low_rank_plus_decay(40, 24, 2, 0.0);
        let r_def =
            RandomizedSvd::factor_into(rank2.as_ref(), 5, 4, 1, 11, Par::Seq, &mut buf, &mut ws)
                .unwrap();
        assert!(orth_err(r_def.u()) <= 1e-13);
        assert!(orth_err(r_def.v()) <= 1e-13);
        assert!(r_def.singular_values()[2] <= 1e-12 * r_def.singular_values()[0]);

        let base = low_rank_plus_decay(32, 20, 3, 0.0);
        let ref_svd = RandomizedSvd::factor_with_par(base.as_ref(), 3, 5, 2, 99, Par::Seq).unwrap();
        for scale in [1e-300_f64, 1e300] {
            let scaled = Mat::from_fn(32, 20, |i, j| base[(i, j)] * scale);
            let got =
                RandomizedSvd::factor_with_par(scaled.as_ref(), 3, 5, 2, 99, Par::Seq).unwrap();
            assert!(orth_err(got.u()) <= 1e-13);
            assert!(orth_err(got.v()) <= 1e-13);
            for i in 0..3 {
                let expected_s = ref_svd.singular_values()[i] * scale;
                assert!(
                    ((got.singular_values()[i] - expected_s) / expected_s).abs() <= 1e-12,
                    "scale={scale:e}, i={i}: got={:e}, expected={expected_s:e}",
                    got.singular_values()[i]
                );
            }
        }
        let sub_scale = crate::scale_by_pow2_exp(1.0, -1050);
        let sub_scaled = Mat::from_fn(32, 20, |i, j| base[(i, j)] * sub_scale);
        let sub_upscaled = Mat::from_fn(32, 20, |i, j| {
            crate::scale_by_pow2_exp(sub_scaled[(i, j)], 1050)
        });
        let sub_exact = ThinSvd::factor_thin(sub_upscaled.as_ref()).unwrap();
        let sub_got =
            RandomizedSvd::factor_with_par(sub_scaled.as_ref(), 3, 5, 2, 99, Par::Seq).unwrap();
        assert!(orth_err(sub_got.u()) <= 1e-13);
        assert!(orth_err(sub_got.v()) <= 1e-13);
        let sub_tol = 4.0 * f64::from_bits(1);
        for (&got_s, &want_up) in sub_got
            .singular_values()
            .iter()
            .zip(sub_exact.singular_values())
        {
            let want_s = crate::scale_by_pow2_exp(want_up, -1050);
            assert!(
                (got_s - want_s).abs() <= sub_tol || ((got_s - want_s) / want_s).abs() <= 1e-8,
                "subnormal scale={sub_scale:e}: got={got_s:e}, expected={want_s:e}"
            );
        }

        // Singular value exceeding f64::MAX must fail closed with NumericalInstability.
        let huge = Mat::from_fn(20, 16, |_, _| 1e308);
        assert!(matches!(
            RandomizedSvd::factor_with_par(huge.as_ref(), 2, 4, 1, 7, Par::Seq),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn seq_par_and_layout_determinism_and_error_validation() {
        let a = low_rank_plus_decay(72, 40, 6, 1e-3);
        let a_rm = a.to_row_major();
        let s1 = RandomizedSvd::factor_with_par(a.as_ref(), 6, 6, 2, 123, Par::Seq).unwrap();
        let s4 = RandomizedSvd::factor_with_par(a.as_ref(), 6, 6, 2, 123, Par::Threads(4)).unwrap();
        let s_rm =
            RandomizedSvd::factor_with_par(a_rm.as_ref(), 6, 6, 2, 123, Par::Threads(4)).unwrap();

        for i in 0..6 {
            assert_eq!(
                s1.singular_values()[i].to_bits(),
                s4.singular_values()[i].to_bits()
            );
            assert_eq!(
                s1.singular_values()[i].to_bits(),
                s_rm.singular_values()[i].to_bits()
            );
        }
        for j in 0..6 {
            for i in 0..72 {
                assert_eq!(s1.u()[(i, j)].to_bits(), s4.u()[(i, j)].to_bits());
            }
            for i in 0..40 {
                assert_eq!(s1.v()[(i, j)].to_bits(), s4.v()[(i, j)].to_bits());
            }
        }

        let empty = Mat::<f64>::zeros(0, 4);
        assert!(matches!(
            RandomizedSvd::factor(empty.as_ref(), 1, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            RandomizedSvd::factor(a.as_ref(), 0, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            RandomizedSvd::factor(a.as_ref(), 41, 2, 0, 1),
            Err(Error::InvalidInput { .. })
        ));

        let mut bad = a.clone();
        bad[(3, 2)] = f64::NAN;
        assert_eq!(
            RandomizedSvd::factor(bad.as_ref(), 4, 2, 0, 1).unwrap_err(),
            Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 2 * 72 + 3,
            }
        );

        let wrong_rows = Mat::<f64>::zeros(39, 8);
        assert!(matches!(
            RandomizedSvd::factor_with_omega(a.as_ref(), wrong_rows.as_ref(), 4, 0, Par::Seq),
            Err(Error::DimensionMismatch {
                expected: 40,
                actual: 39,
                ..
            })
        ));
        let narrow_omega = Mat::<f64>::zeros(40, 3);
        assert!(matches!(
            RandomizedSvd::factor_with_omega(a.as_ref(), narrow_omega.as_ref(), 4, 0, Par::Seq),
            Err(Error::InvalidInput { .. })
        ));
        let mut nan_omega = Mat::<f64>::zeros(40, 8);
        nan_omega[(5, 1)] = f64::INFINITY;
        assert_eq!(
            RandomizedSvd::factor_with_omega(a.as_ref(), nan_omega.as_ref(), 4, 0, Par::Seq)
                .unwrap_err(),
            Error::NonFiniteInput {
                name: "omega".to_owned(),
                index: 40 + 5,
            }
        );
    }
}
