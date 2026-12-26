//! Real symmetric eigendecomposition ($A = Q \Lambda Q^\top$, [`SymEig`]), spectral condition
//! number and positive-semidefinite projections/functions (`condition_number`, `nearest_psd*`,
//! `sqrt_psd`, `inv_sqrt_psd`, `psd_pinv_with_rank`, `effective_rank`, `participation_ratio`), and
//! generalized symmetric-definite eigendecomposition ($A v = \lambda B v$ with $B \succ 0$, [`GenSymEig`]).
//!
//! The solver forms the symmetric part $\frac{1}{2}(A+A^\top)$, chooses
//! power-of-two working units, and reduces to tridiagonal form with
//! blocked Householder reflectors. Below order 128 it uses implicit
//! QR/QL with Wilkinson shifts. Larger problems normally use Cuppen's
//! divide and conquer with Gu–Eisenstat eigenvector reconstruction.
//!
//! An original tridiagonal matrix with a very wide range of magnitudes
//! can stay on QR at any size. The original entries let us check
//! rounding boundaries by exact signs of the leading minors, even if a
//! working entry lost precision during scaling. An unrepresentable
//! eigenvalue produces [`Error::NumericalInstability`].
//!
//! For sensitive two-by-two problems, both solvers can count roots
//! directly from the two input triangles before rounding their average.
//!
//! [`SymEig::nearest_psd`] first tries Gershgorin and shifted Cholesky
//! certificates. A matrix that passes needs no spectral reconstruction.

mod dc;
mod dsygst;
mod pencil;
mod psd;
mod qr_iter;
pub(crate) mod sbr;
mod sbr_stage1;
mod sturm;
pub(crate) mod tridiag;

pub(crate) use dc::{SYMEIG_DC_THRESHOLD, tridiag_eig_dc};
pub(crate) use qr_iter::tridiag_eig_qr;

use linearspan_core::{
    Error, Execution, Mat, MatRef, Par, Result, Workspace, auto_factor_par,
    validate_finite_mat_named,
};

use self::tridiag::{SYMEIG_NB, accumulate_tridiag_q_in_place, tridiag_reduce_in_place};
use crate::spectral::internal_error;
use crate::{ilog2_floor_pos, scale_by_pow2_exp, validate_non_empty_square_mat};

// A smaller pool needs more reflector panels to amortize pool entry
// and packing. At four workers the two child solves, secular columns
// and WY slabs can share the pool from the first D&C size.
const PARALLEL_BASIS_MIN: usize = 224;

/// Minimum matrix order for multi-threaded `SymEig` dispatch (`2 * 192^2 * 8 B = 576 KiB`,
/// exceeding portable 512 KiB L2 cache; smaller L2-resident matrices execute in ~0.55 ms
/// sequentially with zero thread-pool barriers or cross-core cache invalidations).
#[cfg(not(miri))]
const SYMEIG_PAR_MIN: usize = 192;
#[cfg(miri)]
const SYMEIG_PAR_MIN: usize = 1;

fn parallel_basis(n: usize, par: Par) -> bool {
    if !cfg!(feature = "rayon") || n < SYMEIG_DC_THRESHOLD {
        return false;
    }
    let workers = par.partition_budget();
    workers >= 4 || (workers >= 2 && n >= PARALLEL_BASIS_MIN)
}

/// Resolve [`Par::Auto`] and sub-L2 matrix orders once against the whole $n \times n$
/// factorization work threshold so sub-millisecond solves avoid multi-barrier pool overhead while
/// inner panel updates (`syr2k_lower_into`) and Cuppen D&C half-block GEMMs (`dlaed3`) are not
/// re-gated against the rectangular standalone `32M`-FMA GEMM cutoff.
#[inline]
pub(super) fn resolve_symeig_par(n: usize, par: Par) -> Par {
    if n < SYMEIG_PAR_MIN {
        return Par::Seq;
    }
    let effective = match par {
        Par::Auto => auto_factor_par(n, n),
        other => other,
    };
    let budget = effective.partition_budget();
    if budget <= 1 {
        Par::Seq
    } else {
        Par::Threads(budget)
    }
}

/// Scale `v` by $2^{\text{exp}}$ for an arbitrary `i64` shift without `i32` wraparound.
#[inline]
fn scale_by_pow2_i64(v: f64, exp: i64) -> f64 {
    scale_by_pow2_exp(v, exp.clamp(-3000, 3000) as i32)
}

// A half-integer number of minimum subnormals can be representable
// after diagonal equilibration. Keep the division by two separate.
#[inline]
fn symmetric_parts(a: f64, b: f64) -> (f64, i32) {
    if a == b {
        (a, 0)
    } else if a.abs() <= 1.0e300 && b.abs() <= 1.0e300 {
        (a + b, -1)
    } else {
        (0.5 * a + 0.5 * b, 0)
    }
}

#[inline]
pub(super) fn symmetric_avg(a: f64, b: f64) -> f64 {
    let (value, shift) = symmetric_parts(a, b);
    if shift == 0 { value } else { 0.5 * value }
}

pub(super) fn accumulate_short(a: &[f64], taus: &[f64], q: &mut [f64], n: usize) {
    linearspan_blas::blas1::with_fma(
        #[inline(always)]
        move || {
            for (j, &tau) in taus.iter().enumerate().rev() {
                if tau == 0.0 {
                    continue;
                }
                let r = j + 1;
                let w = &a[j * n + r + 1..r * n];
                let (prefix, trailing) = q.split_at_mut((r + 1) * n);
                let lead = &mut prefix[r * n + r..];
                lead[0] = 1.0 - tau;
                let t = &mut lead[1..];
                let (panels, tail) = w.as_chunks::<4>();
                for (wj, columns) in panels.iter().zip(trailing.chunks_exact(4 * n)) {
                    let (a, columns) = columns.split_at(n);
                    let (b, columns) = columns.split_at(n);
                    let (c, d) = columns.split_at(n);
                    for ((((ti, &a), &b), &c), &d) in t
                        .iter_mut()
                        .zip(&a[r + 1..])
                        .zip(&b[r + 1..])
                        .zip(&c[r + 1..])
                        .zip(&d[r + 1..])
                    {
                        *ti = wj[3]
                            .mul_add(d, wj[2].mul_add(c, wj[1].mul_add(b, wj[0].mul_add(a, *ti))));
                    }
                }
                for (&wj, col) in tail
                    .iter()
                    .zip(trailing[panels.len() * 4 * n..].chunks_exact(n))
                {
                    for (ti, &qij) in t.iter_mut().zip(&col[r + 1..]) {
                        *ti = wj.mul_add(qij, *ti);
                    }
                }
                for x in t.iter_mut() {
                    *x *= -tau;
                }
                for (&wj, col) in w.iter().zip(trailing.chunks_exact_mut(n)) {
                    col[r] = -tau * wj;
                    for (qij, &ti) in col[r + 1..].iter_mut().zip(t.iter()) {
                        *qij = wj.mul_add(ti, *qij);
                    }
                }
            }
            for j in 1..n {
                for i in j + 1..n {
                    q.swap(i + j * n, j + i * n);
                }
            }
        },
    );
}

/// Real symmetric eigendecomposition $A = Q \Lambda Q^\top$ with eigenvalues sorted in
/// non-decreasing (ascending) order ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$).
#[derive(Debug, Clone)]
pub struct SymEig {
    eigenvalues: Vec<f64>,
    eigenvectors: Mat<f64>,
}

/// Reusable storage for symmetric eigendecompositions of the same shape.
///
/// Use [`SymEig::factor_into`] to fill the buffer. A failed call leaves the
/// storage reusable and exposes no incomplete decomposition.
pub struct SymEigBuffer {
    output: SymEig,
    work: Mat<f64>,
    off_diag: Vec<f64>,
    taus: Vec<f64>,
    merge: dc::MergeScratch,
    wy: crate::spectral::WyScratch,
    sbr: sbr::SymSbrScratch,
}

impl SymEigBuffer {
    /// Creates an empty reusable buffer with no initial heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn trim_owned_scratch(&mut self, max_bytes: usize) {
        self.output = SymEig {
            eigenvalues: Vec::new(),
            eigenvectors: Mat::default(),
        };
        let f64_elems = self.work.as_ref().as_storage_slice().len()
            + self.off_diag.capacity()
            + self.taus.capacity();
        if f64_elems
            .saturating_mul(size_of::<f64>())
            .saturating_add(self.sbr.retained_bytes())
            > max_bytes
        {
            *self = Self::new();
        }
    }
}

impl Default for SymEigBuffer {
    fn default() -> Self {
        Self {
            output: SymEig {
                eigenvalues: Vec::new(),
                eigenvectors: Mat::default(),
            },
            work: Mat::default(),
            off_diag: Vec::new(),
            taus: Vec::new(),
            merge: dc::MergeScratch::default(),
            wy: crate::spectral::WyScratch::default(),
            sbr: sbr::SymSbrScratch::default(),
        }
    }
}

impl core::fmt::Debug for SymEigBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SymEigBuffer").finish_non_exhaustive()
    }
}

// Between two successive diagonal slots a packed square has exactly
// n off-diagonal entries, in either major order. Inspect both triangles
// before averaging. Discarding the sign bit accepts either signed zero
// without losing a subnormal or accepting a near-diagonal matrix.
pub(super) fn is_diagonal(a: MatRef<'_, f64>) -> bool {
    let n = a.nrows();
    if let Some(data) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        return data[1..]
            .chunks_exact(n + 1)
            .all(|chunk| chunk[..n].iter().fold(0_u64, |mask, x| mask | x.to_bits()) << 1 == 0);
    }
    (0..n).all(|j| (0..n).all(|i| i == j || a[(i, j)] == 0.))
}

#[inline]
fn scan_slice_bounds(slice: &[f64]) -> Option<(f64, f64)> {
    let mut ok = true;
    let mut lo = [f64::INFINITY; 8];
    let mut hi = [0.0_f64; 8];
    let (chunks, tail) = slice.as_chunks::<8>();
    for chunk in chunks {
        for k in 0..8 {
            let v = chunk[k];
            ok &= v.is_finite();
            let mag = v.abs();
            if (mag != 0.0) & (mag < lo[k]) {
                lo[k] = mag;
            }
            if mag > hi[k] {
                hi[k] = mag;
            }
        }
    }
    let mut min_nz = lo.into_iter().fold(f64::INFINITY, f64::min);
    let mut max_abs = hi.into_iter().fold(0.0_f64, f64::max);
    for &v in tail {
        ok &= v.is_finite();
        let mag = v.abs();
        if (mag != 0.0) & (mag < min_nz) {
            min_nz = mag;
        }
        if mag > max_abs {
            max_abs = mag;
        }
    }
    ok.then_some((min_nz, max_abs))
}

fn scan_strided_row_bounds(block: MatRef<'_, f64>) -> Option<(f64, f64)> {
    if let Some(flat) = block.try_as_row_major_slice() {
        return scan_slice_bounds(flat);
    }
    let (data, stride) = block.try_strided_row_major()?;
    let (nrows, ncols) = block.shape();
    let mut min_nz = f64::INFINITY;
    let mut max_abs = 0.0_f64;
    for r in 0..nrows {
        let (lo, hi) = scan_slice_bounds(&data[r * stride..r * stride + ncols])?;
        min_nz = min_nz.min(lo);
        max_abs = max_abs.max(hi);
    }
    Some((min_nz, max_abs))
}

// Scan columns (or contiguous row strips for RowMajor views) in the same pool
// as the subsequent reduction. Each band computes its own extrema on validated
// input. Keep the canonical column-major index even when two workers find
// invalid entries.
pub(super) fn check_input(a: MatRef<'_, f64>, par: Par) -> Result<Option<(f64, f64)>> {
    let n = a.nrows();
    if n > tridiag::PARALLEL_COPY_MIN
        && par.partition_budget() > 1
        && (a.is_col_major() || a.is_row_major())
    {
        let col_major = a.is_col_major();
        let mut parts = [None; 4];
        crate::spectral::parallel_segments(par, &mut parts, 2, |start, group| {
            for (i, slot) in (start..).zip(group) {
                let lo = i * n / 4;
                let len = (i + 1) * n / 4 - lo;
                *slot = if col_major {
                    scan_strided_row_bounds(a.subcols(lo, len)?.transpose())
                } else {
                    scan_strided_row_bounds(a.subrows(lo, len)?)
                };
            }
            Ok(())
        })?;
        let mut min_nz = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        for part in parts {
            let Some((lo, hi)) = part else {
                validate_finite_mat_named("a", a)?;
                return Ok(None);
            };
            min_nz = min_nz.min(lo);
            max_abs = max_abs.max(hi);
        }
        return Ok(Some((min_nz, max_abs)));
    }

    if let Some(flat) = a.try_as_col_major_slice() {
        if let Some(bounds) = scan_slice_bounds(flat) {
            return Ok(Some(bounds));
        }
    } else if a.is_row_major()
        && let Some(bounds) = scan_strided_row_bounds(a)
    {
        return Ok(Some(bounds));
    }
    validate_finite_mat_named("a", a)?;
    Ok(None)
}

// Keep transposed reads within a 32x32 L1-resident stripe. Independent bands
// of output columns can be filled in parallel without changing the rounding of
// symmetric_avg, preserving 0-ULP parity between ColMajor and RowMajor layouts
// (including asymmetric signed zeros) and leaving the strict upper triangle of
// `work` untouched.
pub(super) fn copy_lower_strided<const ROW_MAJOR: bool>(
    input: &[f64],
    ld: usize,
    work: &mut [f64],
    n: usize,
    par: Par,
) -> Result<()> {
    let copy = |lo: usize, batch: &mut [f64], ld_out: usize| {
        const STRIPE: usize = 32;
        for start in (lo..n).step_by(STRIPE) {
            let end = n.min(start + STRIPE);
            for (j, col) in (lo..end).zip(batch.chunks_exact_mut(ld_out)) {
                for i in start.max(j)..end {
                    let (aij, aji) = if ROW_MAJOR {
                        (input[i * ld + j], input[j * ld + i])
                    } else {
                        (input[j * ld + i], input[i * ld + j])
                    };
                    col[i] = symmetric_avg(aij, aji);
                }
            }
        }
    };
    let ld_out = work.len() / n.max(1);
    if n <= tridiag::PARALLEL_COPY_MIN || par.partition_budget() < 2 {
        copy(0, work, ld_out);
        return Ok(());
    }
    let [i, j, k] = tridiag::lower_cuts(n);
    let (a, rest) = work.split_at_mut(i * ld_out);
    let (b, rest) = rest.split_at_mut((j - i) * ld_out);
    let (c, d) = rest.split_at_mut((k - j) * ld_out);
    let mut jobs = [(0, a), (i, b), (j, c), (k, d)];
    crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
        for (start, cols) in group {
            copy(*start, cols, ld_out);
        }
        Ok(())
    })
}

use self::sbr::with_owned_symeig_scratch;

impl SymEig {
    /// Compute the symmetric eigendecomposition $A = Q \Lambda Q^\top$ of `a` with automatic
    /// FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// Fill both triangles. The factorization uses the symmetric part
    /// $(A + A^\top)/2$, so a zero in one triangle halves the corresponding
    /// entry in the other. Power-of-two scaling protects the reduction at
    /// extreme magnitudes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if `a` contains `NaN` or `±Inf`,
    /// [`Error::NumericalInstability`] if a spectral value overflows or an
    /// unrepresentable nonzero mode is detected,
    /// [`Error::ConvergenceFailure`] if tridiagonal QR fails to converge, or
    /// [`Error::AllocationFailed`] on allocation failure.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par(a, Par::Auto)
    }

    /// Compute the symmetric eigendecomposition $A = Q \Lambda Q^\top$ of `a` using an explicit
    /// parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    pub fn factor_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let resolved = if a.nrows() == a.ncols() {
            resolve_symeig_par(a.nrows(), par)
        } else {
            Par::Seq
        };
        with_owned_symeig_scratch(|out, ws| {
            let mut compute = |policy| Self::compute(a, policy, out, ws, false);
            // Enter the pool up front once input copy and trailing syr2k updates also parallelize;
            // for `192 <= n < PARALLEL_COPY_MIN`, keep sequential input staging on the caller thread
            // and enter `with_batch` inside `compute` once for `(tridiag + dc + wy)`.
            if resolved.partition_budget() > 1 && a.nrows() >= tridiag::PARALLEL_COPY_MIN {
                resolved.with_batch(|batch| batch.run(compute))?;
            } else {
                compute(resolved)?;
            }
            Ok(core::mem::replace(
                &mut out.output,
                SymEig {
                    eigenvalues: Vec::new(),
                    eigenvectors: Mat::default(),
                },
            ))
        })
    }

    /// Compute a symmetric eigendecomposition using reusable output and scratch.
    ///
    /// The result borrows only `out`. For fixed shape and parallelism, even a
    /// zero input prepares storage for later dense and clustered spectra. The
    /// caller may immediately reuse `ws` for other operations.
    ///
    /// # Errors
    ///
    /// Same as [`Self::factor`]. On error `out` can be used again.
    pub fn factor_into<'a, 'exec>(
        a: MatRef<'_, f64>,
        par: impl Into<Execution<'exec>>,
        out: &'a mut SymEigBuffer,
        ws: &mut Workspace,
    ) -> Result<&'a Self> {
        par.into().run(|par| Self::compute(a, par, out, ws, true))?;
        Ok(&out.output)
    }

    /// Compute only the eigenvalues of the symmetric part $\frac{1}{2}(A + A^\top)$ in
    /// non-decreasing (ascending) order ($\lambda_0 \le \dots \le \lambda_{n-1}$) with automatic
    /// parallelism dispatch.
    ///
    /// Skips eigenvector accumulation completely and automatically dispatches $n \ge 768$ to
    /// two-stage Successive Band Reduction (SBR) while preserving exact power-of-two scaling,
    /// $2 \times 2$ / Sturm rounding-boundary certification, and `0`-ULP `1T == NT` determinism.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    ///
    /// # Examples
    ///
    /// ```
    /// use linearspan_core::MatRef;
    /// use linearspan_dense::SymEig;
    /// # fn main() -> linearspan_core::Result<()> {
    /// let a = MatRef::from_row_major_slice(&[2.0, 1.0, 1.0, 2.0], 2, 2)?;
    /// let evals = SymEig::eigenvalues_only(a)?;
    /// assert!((evals[0] - 1.0).abs() <= 1e-14);
    /// assert!((evals[1] - 3.0).abs() <= 1e-14);
    /// # Ok(())
    /// # }
    /// ```
    pub fn eigenvalues_only(a: MatRef<'_, f64>) -> Result<Vec<f64>> {
        Self::eigenvalues_only_with_par(a, Par::Auto)
    }

    /// Compute only the eigenvalues of the symmetric part $\frac{1}{2}(A + A^\top)$ in ascending
    /// order using an explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    pub fn eigenvalues_only_with_par(a: MatRef<'_, f64>, par: Par) -> Result<Vec<f64>> {
        let n = validate_non_empty_square_mat("SymEig::eigenvalues_only", a)?;
        let mut out = Vec::new();
        crate::reuse::resize(&mut out, n, 0.0)?;
        let resolved = resolve_symeig_par(n, par);
        linearspan_core::arena::with_tls_workspace(|ws| {
            if resolved.partition_budget() > 1 && n >= SYMEIG_DC_THRESHOLD {
                resolved.with_batch(|batch| {
                    Self::eigenvalues_only_into_with_par(a, &mut out, batch, ws)
                })
            } else {
                Self::eigenvalues_only_into_with_par(a, &mut out, resolved, ws)
            }
        })?;
        Ok(out)
    }

    /// Compute only the eigenvalues of $\frac{1}{2}(A + A^\top)$ into `out_eigenvalues` using
    /// automatic parallelism dispatch and reusable scratch `ws`.
    ///
    /// Any error leaves `out_eigenvalues` untouched. For strictly zero heap allocations in a
    /// parallel loop, prefer [`Self::eigenvalues_only_into_with_par`] inside [`Par::with_batch`].
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`], plus [`Error::DimensionMismatch`] if
    /// `out_eigenvalues.len() != a.nrows()`.
    pub fn eigenvalues_only_into(
        a: MatRef<'_, f64>,
        out_eigenvalues: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        Self::eigenvalues_only_into_with_par(a, out_eigenvalues, Par::Auto, ws)
    }

    /// Compute only the eigenvalues of $\frac{1}{2}(A + A^\top)$ into `out_eigenvalues` using an
    /// explicit [`Execution`] policy (`Par` or [`Par::with_batch`] token) and reusable `ws`
    /// (`0` heap allocations after warm-up or [`Self::eigenvalues_only_workspace_bytes`] sizing).
    ///
    /// Any error leaves `out_eigenvalues` untouched.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::eigenvalues_only_into`].
    pub fn eigenvalues_only_into_with_par<'exec>(
        a: MatRef<'_, f64>,
        out_eigenvalues: &mut [f64],
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        symeig_values_only_into(a, out_eigenvalues, par, ws)
    }

    /// Sufficient 64-byte aligned [`Workspace`] capacity in bytes for
    /// [`Self::eigenvalues_only_into`] / [`Self::eigenvalues_only_into_with_par`] on an $n \times n$
    /// matrix under execution policy `par`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the required byte count overflows `usize`.
    pub fn eigenvalues_only_workspace_bytes<'exec>(
        n: usize,
        par: impl Into<Execution<'exec>>,
    ) -> Result<usize> {
        symeig_values_only_workspace_bytes(n, par)
    }

    fn compute(
        a: MatRef<'_, f64>,
        par: Par,
        out: &mut SymEigBuffer,
        ws: &mut Workspace,
        reusable: bool,
    ) -> Result<()> {
        use crate::reuse::{resize, resize_mat};

        let n = validate_non_empty_square_mat("SymEig::factor", a)?;
        let par = resolve_symeig_par(n, par);
        let bounds = check_input(a, par)?;
        let SymEigBuffer {
            output:
                Self {
                    eigenvalues: d,
                    eigenvectors: q,
                },
            work,
            off_diag,
            taus,
            merge,
            wy,
            sbr,
        } = out;
        resize_mat(q, n, n)?;
        resize(d, n, 0.0)?;
        if n == 1 {
            q[(0, 0)] = 1.0;
            d[0] = if a[(0, 0)] == 0.0 { 0.0 } else { a[(0, 0)] };
            return Ok(());
        }

        // A diagonal spectrum needs neither equilibration nor iteration.
        // Reusable calls still prepare for a dense matrix of this size.
        let diagonal = is_diagonal(a);
        let reduced = n >= SYMEIG_DC_THRESHOLD;
        let use_sbr = n >= sbr::SYMEIG_SBR_FULL_THRESHOLD;
        if reusable || !diagonal {
            resize_mat(work, n, n)?;
            // One extra slot allows rank certification after back-scaling.
            resize(off_diag, n, 0.0)?;
            resize(taus, n - 2, 0.0)?;
            if reduced {
                let mut needed = if reusable || use_sbr {
                    dc::dc_merge_bytes(n, n, par)?
                } else {
                    dc::dc_ws_only_bytes(n, par)?
                };
                if use_sbr {
                    needed = needed
                        .max(sbr::sy2sb_frame_bytes(n, sbr::SBR_B_LARGE, par)?)
                        .max(sbr::wy2_wy1_workspace_bytes(n, sbr::SBR_B_LARGE, par)?);
                } else {
                    let trd_syr2k =
                        linearspan_blas::blas3::syrk_lower_workspace_bytes(n, SYMEIG_NB, par)?;
                    let trd_symv = if n >= tridiag::PARALLEL_PANEL_MIN {
                        Workspace::bytes_for::<f64>(10 * n)?
                    } else {
                        0
                    };
                    needed = needed
                        .max(tridiag::accumulate_tridiag_q_ws_bytes(n, par)?)
                        .max(trd_syr2k)
                        .max(trd_symv);
                }
                ws.preallocate(needed)?;
                if reusable {
                    merge.reserve(n, par)?;
                    if use_sbr {
                        sbr.prepare(n, sbr::SBR_B_LARGE)?;
                    }
                }
            } else if reusable && n > SYMEIG_NB + 1 {
                // A single unblocked tail and its packed direct basis use
                // only the output buffers and bounded stack scratch.
                let k = (n - 2).min(SYMEIG_NB);
                let wy_bytes =
                    linearspan_blas::block_householder_workspace_bytes(n - 1, k, n, par)?;
                let panel = linearspan_blas::blas3::gemm_workspace_bytes(n, n, k, par)?;
                ws.preallocate(wy_bytes.max(panel))?;
            }
        }
        if diagonal {
            q.as_mut().fill(0.0);
            for i in 0..n {
                d[i] = a[(i, i)];
                q[(i, i)] = 1.0;
            }
            return qr_iter::sort_eigenpairs_in_place(d, q.as_mut());
        }

        let (min_nonzero, max_abs) = bounds.unwrap_or_else(|| crate::spectral::magnitude_bounds(a));
        let min_exp = ilog2_floor_pos(min_nonzero);
        let max_exp = ilog2_floor_pos(max_abs);
        if n == 2 && pencil::needs_symmetric(a, min_exp, max_exp) {
            return pencil::symmetric(a, d, q);
        }
        let scaling = sturm::Scaling::new(a, min_exp, max_exp);
        let global_shift = scaling.shift();
        let reduced = reduced && !scaling.use_qr();
        let mut work = work.as_mut();
        // Only the lower triangle participates in the reduction.
        if global_shift == 0
            && let Some(work_slice) = work.reborrow_mut().try_as_col_major_slice_mut()
        {
            if let Some((input, ld)) = a.try_strided_col_major() {
                copy_lower_strided::<false>(input, ld, work_slice, n, par)?;
            } else if let Some((input, ld)) = a.try_strided_row_major() {
                copy_lower_strided::<true>(input, ld, work_slice, n, par)?;
            } else {
                for j in 0..n {
                    work[(j, j)] = a[(j, j)];
                    for i in (j + 1)..n {
                        work[(i, j)] = symmetric_avg(a[(i, j)], a[(j, i)]);
                    }
                }
            }
        } else {
            const STRIPE: usize = 32;
            for start in (0..n).step_by(STRIPE) {
                let end = n.min(start + STRIPE);
                for j in 0..end {
                    if j >= start {
                        work[(j, j)] = scale_by_pow2_exp(a[(j, j)], global_shift);
                    }
                    for i in start.max(j + 1)..end {
                        work[(i, j)] = if global_shift > 0 {
                            let aij = scale_by_pow2_exp(a[(i, j)], global_shift);
                            let aji = scale_by_pow2_exp(a[(j, i)], global_shift);
                            0.5 * (aij + aji)
                        } else {
                            scale_by_pow2_exp(symmetric_avg(a[(i, j)], a[(j, i)]), global_shift)
                        };
                    }
                }
            }
        }

        let e = &mut off_diag[..n - 1];
        let global_shift = if use_sbr && reduced {
            let tridiagonal_input = work
                .as_ref()
                .try_as_col_major_slice()
                .is_some_and(|s| is_tridiagonal_lower(s, n, n));
            sbr::factor_symeig_sbr_equilibrated(
                work.reborrow_mut(),
                d,
                e,
                q.as_mut(),
                sbr::SBR_B_LARGE,
                par,
                ws,
                sbr,
                merge,
                |d_sbr, e_sbr| {
                    if tridiagonal_input {
                        scaling.restore_pairs(d_sbr, e_sbr, &[])
                    } else {
                        global_shift
                    }
                },
            )
            .map_err(internal_error)?
        } else {
            // Q is not live until the tridiagonal solve. Lend its first panel
            // to the reduction, which clears W before each use.
            if reduced && !reusable && par.partition_budget() > 1 && n < tridiag::PARALLEL_COPY_MIN
            {
                par.with_batch(|batch| {
                    batch.run(|p| -> Result<i32> {
                        tridiag_reduce_in_place(work.reborrow_mut(), d, e, taus, p, ws, q.as_mut())
                            .map_err(internal_error)?;
                        let gs = scaling.restore_pairs(d, e, taus);
                        dc::tridiag_eig_dc_ws_only(d, e, q.as_mut(), p, ws)
                            .map_err(internal_error)?;
                        accumulate_tridiag_q_in_place(
                            work.as_ref(),
                            taus,
                            q.as_mut(),
                            true,
                            p,
                            ws,
                            wy,
                        )
                        .map_err(internal_error)?;
                        Ok(gs)
                    })
                })?
            } else {
                tridiag_reduce_in_place(work.reborrow_mut(), d, e, taus, par, ws, q.as_mut())
                    .map_err(internal_error)?;
                let gs = scaling.restore_pairs(d, e, taus);
                if reduced {
                    if reusable {
                        tridiag_eig_dc(d, e, q.as_mut(), par, ws, merge).map_err(internal_error)?;
                    } else {
                        dc::tridiag_eig_dc_ws_only(d, e, q.as_mut(), par, ws)
                            .map_err(internal_error)?;
                    }
                }
                accumulate_tridiag_q_in_place(
                    work.as_ref(),
                    taus,
                    q.as_mut(),
                    reduced,
                    par,
                    ws,
                    wy,
                )
                .map_err(internal_error)?;
                if !reduced {
                    tridiag_eig_qr(d, e, q.as_mut()).map_err(internal_error)?;
                }
                gs
            }
        };

        if scaling.restore(d, global_shift, ws.scope())? {
            // The reflectors and off-diagonal are dead. Reuse their storage
            // for the modular rank witness, including after a zero warm-up.
            let retained = d.iter().filter(|&&value| value != 0.0).count();
            let basis = work
                .try_as_col_major_slice_mut()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "SymEig requires column-major scratch".to_owned(),
                })?;
            crate::spectral_rank::check_rank(a, true, retained, basis, off_diag)?;
        }
        let q = q
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "SymEig requires column-major output".to_owned(),
            })?;
        crate::spectral::parallel_segments(par, q, tridiag::PARALLEL_COPY_MIN.pow(2), |_, part| {
            linearspan_core::validate_finite_slice_named("eigenvectors", part)
        })
        .map_err(|_| Error::NumericalInstability {
            detail: "SymEig::factor produced non-finite eigenvector entries".to_owned(),
        })?;

        Ok(())
    }

    /// Solve the symmetric eigenproblem directly from an already-populated, unscaled,
    /// certificate-free lower triangle in `out.work` (`n > 2`, `min_exp >= -250`, `max_exp <= 250`),
    /// avoiding a duplicate $n \times n$ matrix allocation, upper-triangle mirror, and lower copy
    /// inside [`GenSymEig`].
    pub(super) fn solve_unscaled_work(
        out: &mut SymEigBuffer,
        par: Par,
        ws: &mut Workspace,
    ) -> Result<()> {
        let SymEigBuffer {
            output:
                Self {
                    eigenvalues: d,
                    eigenvectors: q,
                },
            work,
            off_diag,
            taus,
            merge,
            wy,
            sbr,
        } = out;
        let n = work.nrows();
        let reduced = n >= SYMEIG_DC_THRESHOLD;
        let use_sbr = n >= sbr::SYMEIG_SBR_FULL_THRESHOLD;
        let e = &mut off_diag[..n - 1];
        let taus_active = &mut taus[..n - 2];
        if use_sbr && reduced {
            sbr::factor_symeig_sbr_equilibrated(
                work.as_mut(),
                d,
                e,
                q.as_mut(),
                sbr::SBR_B_LARGE,
                par,
                ws,
                sbr,
                merge,
                |_, _| 0,
            )
            .map_err(internal_error)?;
        } else {
            tridiag_reduce_in_place(work.as_mut(), d, e, taus_active, par, ws, q.as_mut())
                .map_err(internal_error)?;
            if reduced {
                tridiag_eig_dc(d, e, q.as_mut(), par, ws, merge).map_err(internal_error)?;
            }
            accumulate_tridiag_q_in_place(
                work.as_ref(),
                taus_active,
                q.as_mut(),
                reduced,
                par,
                ws,
                wy,
            )
            .map_err(internal_error)?;
            if !reduced {
                tridiag_eig_qr(d, e, q.as_mut()).map_err(internal_error)?;
            }
        }

        let mut finite_d = true;
        for val in d.iter_mut() {
            finite_d &= val.is_finite();
            if *val == 0.0 {
                *val = 0.0;
            }
        }
        if !finite_d {
            return Err(Error::NumericalInstability {
                detail: "SymEig::factor produced non-finite eigenvalue entries".to_owned(),
            });
        }
        let q_slice = q
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "SymEig requires column-major output".to_owned(),
            })?;
        crate::spectral::parallel_segments(
            par,
            q_slice,
            tridiag::PARALLEL_COPY_MIN.pow(2),
            |_, part| linearspan_core::validate_finite_slice_named("eigenvectors", part),
        )
        .map_err(|_| Error::NumericalInstability {
            detail: "SymEig::factor produced non-finite eigenvector entries".to_owned(),
        })
    }

    /// Eigenvalues in non-decreasing (ascending) order ($\lambda_0 \le \dots \le \lambda_{n-1}$).
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Orthonormal eigenvector matrix $Q \in \mathbb{R}^{n \times n}$ ($Q^\top Q = I_n$), where
    /// column `j` is the unit eigenvector corresponding to `self.eigenvalues()[j]`.
    #[inline]
    #[must_use]
    pub fn eigenvectors(&self) -> MatRef<'_, f64> {
        self.eigenvectors.as_ref()
    }

    /// Matrix dimension / eigenvalue count $n$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Returns `true` if empty (always `false` for validated non-empty matrices).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.eigenvalues.is_empty()
    }

    /// Spectral 2-norm condition number $\kappa_2(A) = \max_i |\lambda_i| / \min_i |\lambda_i|$,
    /// matching [`crate::ThinSvd::condition_number`] across positive-definite, negative-definite,
    /// and indefinite symmetric matrices.
    ///
    /// Returns [`f64::INFINITY`] when `self` is empty, singular ($\min_i |\lambda_i| = 0$),
    /// contains a non-finite eigenvalue, or when the ratio exceeds [`f64::MAX`]. Callers requiring
    /// positive-definite gating can inspect [`Self::eigenvalues`] (sorted in ascending order, so
    /// $\lambda_{\min}$ is the first element).
    #[must_use]
    pub fn condition_number(&self) -> f64 {
        if self.eigenvalues.is_empty() {
            return f64::INFINITY;
        }
        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0_f64;
        for &ev in &self.eigenvalues {
            let a = ev.abs();
            if !a.is_finite() || a == 0.0 {
                return f64::INFINITY;
            }
            min_abs = min_abs.min(a);
            max_abs = max_abs.max(a);
        }
        let max_e = ilog2_floor_pos(max_abs);
        let min_e = ilog2_floor_pos(min_abs);
        let ratio_mant = scale_by_pow2_exp(max_abs, -max_e) / scale_by_pow2_exp(min_abs, -min_e);
        scale_by_pow2_i64(ratio_mant, i64::from(max_e) - i64::from(min_e))
    }

    /// Roy–Vetterli (2007) spectral-entropy effective rank:
    ///
    /// $$\operatorname{erank}(A) = \exp\!\left(-\sum_{i=0}^{n-1} p_i \ln p_i\right), \quad
    /// p_i = \frac{|\lambda_i|}{\sum_{j=0}^{n-1} |\lambda_j|}.$$
    ///
    /// Normalizes $|\lambda_i|$ by an exact power of two (`scale_by_pow2_exp`) before summing so
    /// `effective_rank` is `0`-ULP invariant under dyadic scaling across the entire finite `f64`
    /// range (`f64::from_bits(1)..=f64::MAX`), returning `0.0` for the zero matrix and a value in
    /// `[1.0, self.len() as f64]` otherwise.
    #[must_use]
    pub fn effective_rank(&self) -> f64 {
        let max_abs = self
            .eigenvalues
            .iter()
            .fold(0.0_f64, |acc, &ev| acc.max(ev.abs()));
        if max_abs <= 0.0 || !max_abs.is_finite() {
            return 0.0;
        }
        let max_exp = ilog2_floor_pos(max_abs);
        let mut sum_w = 0.0_f64;
        for &ev in &self.eigenvalues {
            sum_w += scale_by_pow2_exp(ev.abs(), -max_exp);
        }
        if sum_w <= 0.0 || !sum_w.is_finite() {
            return 0.0;
        }
        let mut entropy = 0.0_f64;
        for &ev in &self.eigenvalues {
            let p = scale_by_pow2_exp(ev.abs(), -max_exp) / sum_w;
            if p > 0.0 {
                entropy = (-p).mul_add(p.ln(), entropy);
            }
        }
        entropy.exp().clamp(1.0, self.eigenvalues.len() as f64)
    }

    /// Eigenvalue participation ratio (inverse Herfindahl / effective number of independent PSD
    /// modes):
    ///
    /// $$N_{\text{eff}}(A) = \frac{\left(\sum_{\lambda_i > 0} \lambda_i\right)^2}
    /// {\sum_{\lambda_i > 0} \lambda_i^2}.$$
    ///
    /// Normalizes positive eigenvalues by an exact power of two (`0`-ULP dyadic scale invariance),
    /// returning `0.0` when all eigenvalues satisfy $\lambda_i \le 0$ and a value in
    /// `[1.0, self.len() as f64]` whenever at least one positive eigenvalue exists.
    #[must_use]
    pub fn participation_ratio(&self) -> f64 {
        let max_pos = self.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        if max_pos <= 0.0 || !max_pos.is_finite() {
            return 0.0;
        }
        let max_exp = ilog2_floor_pos(max_pos);
        let mut sum_u = 0.0_f64;
        let mut sum_u2 = 0.0_f64;
        for &lam in &self.eigenvalues {
            if lam > 0.0 {
                let u = scale_by_pow2_exp(lam, -max_exp);
                sum_u += u;
                sum_u2 = u.mul_add(u, sum_u2);
            }
        }
        if sum_u2 > 0.0 && sum_u.is_finite() && sum_u2.is_finite() {
            ((sum_u * sum_u) / sum_u2).clamp(1.0, self.eigenvalues.len() as f64)
        } else {
            0.0
        }
    }
}

/// Generalized symmetric-definite eigendecomposition solving $A v = \lambda B v$ for symmetric $A$
/// and symmetric positive-definite $B \succ 0$.
///
/// Eigenvalues are sorted in non-decreasing (ascending) order
/// ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$), and the eigenvector matrix
/// $V \in \mathbb{R}^{n \times n}$ is $B$-orthonormal ($V^\top B V = I_n$, $A V = B V \Lambda$).
#[derive(Debug, Clone)]
pub struct GenSymEig {
    eigenvalues: Vec<f64>,
    eigenvectors: Mat<f64>,
}

impl GenSymEig {
    /// Solve the generalized symmetric-definite eigenproblem $A v = \lambda B v$ ($B \succ 0$)
    /// with automatic FLOP- and outer-Rayon-aware parallelism dispatch.
    ///
    /// Fill both triangles of `a` and `b`. The solver averages each
    /// off-diagonal pair before the reduction. If both symmetric parts
    /// are diagonal, it divides corresponding entries directly.
    ///
    /// Otherwise it reduces $M = L^{-1} \operatorname{sym}(A) L^{-\top}$ via blocked
    /// lower-triangle `dsygst` congruence (directly from [`crate::Cholesky`] on well-scaled
    /// ordinary-range pencils, or with [`crate::EquilibratedCholesky`] dyadic equilibration
    /// $C_B = D_B B D_B = L_C L_C^\top$ across extreme exponent spans), followed by [`SymEig`]
    /// and triangular back-transformation $V = D_B L_C^{-\top} U$ using the same worker budget.
    /// For a nearly singular two-by-two `b` or a spectrum near a range
    /// boundary, the solver checks the original entries and verifies
    /// the stored columns in the inner product defined by `b`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` or `b` is empty, [`Error::DimensionMismatch`] if
    /// `a` or `b` is not square or `a.shape() != b.shape()`, [`Error::NonFiniteInput`] on
    /// non-finite entries, [`Error::NotPositiveDefinite`] if `b` (symmetrized) is not strictly
    /// positive definite, [`Error::ConvergenceFailure`] if tridiagonal QR fails to converge, or
    /// [`Error::AllocationFailed`] on allocation failure. Returns
    /// [`Error::NumericalInstability`] for a detected loss of range or
    /// when the two-by-two basis loses orthogonality after rounding.
    pub fn factor(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par(a, b, auto_factor_par(a.nrows(), a.ncols()))
    }

    /// Solve $A v = \lambda B v$ ($B \succ 0$) using an explicit parallelism policy `par`.
    ///
    /// # Errors
    ///
    /// Same error conditions as [`Self::factor`].
    pub fn factor_with_par(a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: Par) -> Result<Self> {
        let n = validate_non_empty_square_mat("GenSymEig::factor a", a)?;
        let nb = validate_non_empty_square_mat("GenSymEig::factor b", b)?;
        if n != nb {
            return Err(Error::DimensionMismatch {
                context: "GenSymEig::factor (a vs b dimension)".to_owned(),
                expected: n,
                actual: nb,
            });
        }
        let ord_a = dsygst::check_ordinary_or_validate_finite("a", a)?;
        let ord_b = dsygst::check_ordinary_or_validate_finite("b", b)?;

        // Opposite entries cancel exactly even at the ends of the f64 range.
        let diagonal =
            |x: MatRef<'_, f64>| (0..n).all(|j| (j + 1..n).all(|i| x[(i, j)] == -x[(j, i)]));
        if diagonal(a) && diagonal(b) {
            return Self::diagonal(a, b);
        }

        let trial = Self::reduce(a, b, ord_a, ord_b, par);
        if n == 2 {
            pencil::finish(a, b, trial)
        } else {
            trial
        }
    }

    fn reduce(
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        ord_a: bool,
        ord_b: bool,
        par: Par,
    ) -> Result<Self> {
        dsygst::reduce_gen_sym_eig(a, b, ord_a, ord_b, par)
    }

    // A single division rounds each root once. Two solves with sqrt(B_ii)
    // can round a true underflow back to the smallest subnormal.
    fn diagonal(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Self> {
        let n = a.nrows();
        let mut eigenvectors = Mat::<f64>::try_zeros(n, n)?;
        // Check every B pivot before any eigenvalue range error. A positive
        // binary64 pivot has a reciprocal square root in [2^-512, 2^537].
        for i in 0..n {
            eigenvectors[(i, i)] = crate::cholesky::cholesky_pivot(b[(i, i)], i)?.recip();
        }
        let mut eigenvalues = Vec::new();
        crate::reuse::reserve(&mut eigenvalues, n)?;
        for i in 0..n {
            let value = a[(i, i)] / b[(i, i)];
            if !value.is_finite() || (value == 0.0 && a[(i, i)] != 0.0) {
                return Err(Error::NumericalInstability {
                    detail: "diagonal generalized eigenvalue is out of range".to_owned(),
                });
            }
            eigenvalues.push(if value == 0. { 0. } else { value });
        }
        qr_iter::sort_eigenpairs_in_place(&mut eigenvalues, eigenvectors.as_mut())?;
        Ok(Self {
            eigenvalues,
            eigenvectors,
        })
    }

    /// Generalized eigenvalues in non-decreasing (ascending) order
    /// ($\lambda_0 \le \dots \le \lambda_{n-1}$).
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// $B$-orthonormal generalized eigenvector matrix $V \in \mathbb{R}^{n \times n}$ satisfying
    /// $V^\top B V = I_n$ and $A V = B V \Lambda$.
    #[inline]
    #[must_use]
    pub fn eigenvectors(&self) -> MatRef<'_, f64> {
        self.eigenvectors.as_ref()
    }

    /// Matrix dimension / eigenvalue count $n$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Returns `true` if empty (always `false` for validated non-empty matrices).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.eigenvalues.is_empty()
    }
}

#[inline]
const fn symeig_alloc_overflow() -> Error {
    Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    }
}

/// Zero-allocation exact $2 \times 2$ symmetric eigenvalue certification preserving hidden low
/// off-diagonal sum parts, subnormal rounding midpoints, and overflow boundaries (`0` heap allocs).
#[cold]
fn solve_symmetric_pair_values_only(a: MatRef<'_, f64>, roots: &mut [f64]) -> Result<()> {
    use linearspan_core::exact::{scaled_quadruple_sum, scaled_triple_sum};
    let pair_count = |weight: f64, x: f64, y: f64| -> Result<(usize, usize)> {
        let p = [[a[(0, 0)], 2.0 * weight], [-2.0, x], [-2.0, y]];
        let r = [[a[(1, 1)], 2.0 * weight], [-2.0, x], [-2.0, y]];
        let q = [[a[(0, 1)], weight], [a[(1, 0)], weight]];
        let pr = p
            .into_iter()
            .flat_map(|[u, v]| r.map(|[s, t]| [u, v, s, t]));
        let qq = q
            .into_iter()
            .flat_map(|[u, v]| q.map(|[s, t]| [-u, v, s, t]));
        let (det, _) = scaled_quadruple_sum(pr.chain(qq))?;
        if det < 0.0 {
            return Ok((1, 0));
        }
        let (trace, _) = scaled_triple_sum(p.into_iter().chain(r).map(|[u, v]| [u, v, 1.0]))?;
        let zero = if det > 0.0 {
            0
        } else if trace == 0.0 {
            2
        } else {
            1
        };
        Ok((if trace < 0.0 { 2 - zero } else { 0 }, zero))
    };

    let (x, y, u, v) = (a[(0, 0)], a[(1, 1)], a[(0, 1)], a[(1, 0)]);
    let (pa_m, _) = scaled_triple_sum([[x, y, 4.0], [-u, u, 1.0], [-u, v, 2.0], [-v, v, 1.0]])?;
    let (c_m, _) = scaled_triple_sum([[x, 2.0, 1.0], [y, 2.0, 1.0]])?;
    let negative = if pa_m < 0.0 {
        1
    } else if c_m < 0.0 {
        1 + usize::from(pa_m > 0.0)
    } else {
        0
    };
    let zero = usize::from(pa_m == 0.0) * (1 + usize::from(c_m == 0.0));
    let h = symmetric_avg(u, v);
    let mid = 0.5 * x + 0.5 * y;
    let rad = linearspan_core::l2_norm(&[0.5 * x - 0.5 * y, h]);
    roots[0] = mid - rad;
    roots[1] = mid + rad;

    for (i, root) in roots.iter_mut().enumerate() {
        if (negative..negative + zero).contains(&i) {
            *root = 0.0;
            continue;
        }
        let sign = if i < negative { -1.0 } else { 1.0 };
        let seed = if root.is_finite() {
            root.abs()
        } else {
            f64::MAX
        };
        *root = sturm::rounded_root(i, i < negative, seed, |bits| {
            let val = sign * f64::from_bits(bits);
            if bits == f64::MAX.to_bits() {
                pair_count(1.0, val, sign * crate::pow2_f64(970))
            } else {
                pair_count(2.0, val, sign * f64::from_bits(bits + 1))
            }
        })?;
        if !root.is_finite() || *root == 0.0 {
            return Err(Error::NumericalInstability {
                detail: "a symmetric eigenvalue is out of range".to_owned(),
            });
        }
    }
    Ok(())
}

/// Check whether a column-major lower-triangular matrix with column stride `ld` is genuinely
/// tridiagonal (`A[i, j] == 0` for all `i >= j + 2`) BEFORE Stage-1/Stage-2 band reduction mutates `work`.
fn is_tridiagonal_lower(work_col_major: &[f64], ld: usize, n: usize) -> bool {
    (0..n.saturating_sub(2)).all(|j| {
        work_col_major[j * ld + j + 2..j * ld + n]
            .iter()
            .all(|&v| v == 0.0)
    })
}

/// Padded column stride for values-only SBR internal `work` buffer: adds one 64-byte cache line
/// (`+8` `f64`s) whenever `n >= SYMEIG_SBR_VALUES_THRESHOLD` is a multiple of `64` floats,
/// eliminating power-of-two L1d/L2/dTLB set-associative conflict misses during Stage-1 panels.
#[inline]
pub(super) const fn values_only_work_ld(n: usize) -> usize {
    if !cfg!(miri) && n >= sbr::SYMEIG_SBR_VALUES_THRESHOLD && n.is_multiple_of(64) {
        n + 8
    } else {
        n
    }
}

/// Sufficient 64-byte aligned [`Workspace`] byte capacity for [`symeig_values_only_into`] on an
/// $n \times n$ matrix under execution policy `par`.
pub(crate) fn symeig_values_only_workspace_bytes<'exec>(
    n: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if n <= 1 {
        return Ok(0);
    }
    par.into().run(|par| {
        let par = resolve_symeig_par(n, par);
        let ld_work = values_only_work_ld(n);
        let work_elems = ld_work.checked_mul(n).ok_or_else(symeig_alloc_overflow)?;
        let work_bytes = Workspace::bytes_for::<f64>(work_elems)?;
        let d_bytes = Workspace::bytes_for::<f64>(n)?;
        let e_bytes = Workspace::bytes_for::<f64>(n)?;

        let tau_bytes = Workspace::bytes_for::<f64>(n.saturating_sub(2).max(1))?;
        let w_bytes = Workspace::bytes_for::<f64>(
            n.checked_mul(SYMEIG_NB).ok_or_else(symeig_alloc_overflow)?,
        )?;
        let trd_frame = tridiag::tridiag_reduce_par_frame_bytes(n, par)?;
        let reduce_1stage = tau_bytes
            .checked_add(w_bytes)
            .and_then(|v| v.checked_add(d_bytes))
            .and_then(|v| v.checked_add(trd_frame))
            .ok_or_else(symeig_alloc_overflow)?;

        let reduce_2stage = if n >= sbr::SYMEIG_SBR_VALUES_THRESHOLD {
            let b = sbr::values_only_band(n);
            let ab_bytes = Workspace::bytes_for::<f64>(
                (2 * b).checked_mul(n).ok_or_else(symeig_alloc_overflow)?,
            )?;
            let sy2sb_bytes = sbr::sy2sb_frame_bytes(n, b, par)?;
            ab_bytes
                .checked_add(sy2sb_bytes)
                .ok_or_else(symeig_alloc_overflow)?
        } else {
            0
        };

        let sturm_bytes = if n >= SYMEIG_DC_THRESHOLD {
            let words = n
                .checked_mul(2101)
                .map(|bits| bits.div_ceil(30) + 4)
                .and_then(|w| w.checked_mul(3))
                .ok_or_else(symeig_alloc_overflow)?;
            Workspace::bytes_for::<i64>(words)?
        } else {
            0
        };

        let dc_vals_bytes = if n >= SYMEIG_DC_THRESHOLD {
            sbr::dc_values_only_frame_bytes(n)?
        } else {
            0
        };

        let transient = reduce_1stage
            .max(reduce_2stage)
            .max(sturm_bytes)
            .max(dc_vals_bytes);
        work_bytes
            .checked_add(d_bytes)
            .and_then(|v| v.checked_add(e_bytes))
            .and_then(|v| v.checked_add(transient))
            .ok_or_else(symeig_alloc_overflow)
    })
}

/// Compute all $n$ eigenvalues of the symmetric part $\frac{1}{2}(A + A^\top)$ of `a` in
/// ascending order into `out_eigenvalues`, skipping eigenvector accumulation (`WY1`/`WY2`) while
/// activating 2-stage SBR (`sy2sb + sb2st`) at $n \ge 768$ and performing strictly `0` heap
/// allocations on a warmed [`Workspace`].
///
/// Atomic fail-closed semantics: any error leaves `out_eigenvalues` completely untouched.
pub(crate) fn symeig_values_only_into<'exec>(
    a: MatRef<'_, f64>,
    out_eigenvalues: &mut [f64],
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_non_empty_square_mat("SymEig::eigenvalues_only", a)?;
    if out_eigenvalues.len() != n {
        return Err(Error::DimensionMismatch {
            context: "SymEig::eigenvalues_only_into output length".to_owned(),
            expected: n,
            actual: out_eigenvalues.len(),
        });
    }
    par.into()
        .run(|par| compute_symeig_values_only(a, out_eigenvalues, par, ws, None))
}

pub(crate) fn compute_symeig_values_only(
    a: MatRef<'_, f64>,
    out_eigenvalues: &mut [f64],
    par: Par,
    ws: &mut Workspace,
    forced_sbr_band: Option<usize>,
) -> Result<()> {
    use linearspan_core::MatMut;

    let n = a.nrows();
    let par = resolve_symeig_par(n, par);
    let bounds = check_input(a, par)?;
    if n == 1 {
        let v = a[(0, 0)];
        out_eigenvalues[0] = if v == 0.0 { 0.0 } else { v };
        return Ok(());
    }

    let ld_work = values_only_work_ld(n);
    let work_elems = ld_work.checked_mul(n).ok_or_else(symeig_alloc_overflow)?;
    let base_needed = symeig_values_only_workspace_bytes(n, par)?;
    let needed = match forced_sbr_band {
        Some(b) => {
            let b_work = Workspace::bytes_for::<f64>(work_elems)?;
            let b_vec = Workspace::bytes_for::<f64>(n)?;
            let b_ab = Workspace::bytes_for::<f64>(
                (2 * b).checked_mul(n).ok_or_else(symeig_alloc_overflow)?,
            )?;
            let b_sy2sb = sbr::sy2sb_frame_bytes(n, b, par)?;
            b_work
                .checked_add(b_vec)
                .and_then(|v| v.checked_add(b_vec))
                .and_then(|v| v.checked_add(b_ab))
                .and_then(|v| v.checked_add(b_sy2sb))
                .ok_or_else(symeig_alloc_overflow)?
                .max(base_needed)
        }
        None => base_needed,
    };
    let frame = ws.try_scope(needed)?;
    let (work_slice, f1) = frame.try_alloc::<f64>(work_elems)?;
    let (d_buf, f2) = f1.try_alloc::<f64>(n)?;
    let (e_buf, mut scratch) = f2.try_alloc::<f64>(n)?;

    if is_diagonal(a) && forced_sbr_band.is_none() {
        for (slot, i) in d_buf.iter_mut().zip(0..n) {
            let v = a[(i, i)];
            *slot = if v == 0.0 { 0.0 } else { v };
        }
        d_buf.sort_unstable_by(f64::total_cmp);
        out_eigenvalues.copy_from_slice(d_buf);
        return Ok(());
    }

    let (min_nonzero, max_abs) = bounds.unwrap_or_else(|| crate::spectral::magnitude_bounds(a));
    if max_abs == 0.0 && forced_sbr_band.is_none() {
        out_eigenvalues.fill(0.0);
        return Ok(());
    }
    let min_exp = ilog2_floor_pos(min_nonzero);
    let max_exp = ilog2_floor_pos(max_abs);
    if n == 2 && forced_sbr_band.is_none() && pencil::needs_symmetric(a, min_exp, max_exp) {
        solve_symmetric_pair_values_only(a, d_buf)?;
        out_eigenvalues.copy_from_slice(d_buf);
        return Ok(());
    }

    let scaling = sturm::Scaling::new(a, min_exp, max_exp);
    let mut global_shift = scaling.shift();
    let sbr_band = match forced_sbr_band {
        Some(b) => Some(b),
        None if n >= sbr::SYMEIG_SBR_VALUES_THRESHOLD && !scaling.use_qr() => {
            Some(sbr::values_only_band(n))
        }
        None => None,
    };
    let ld_eff = if sbr_band.is_some() { ld_work } else { n };
    let work_active = &mut work_slice[..ld_eff * n];

    if global_shift == 0 {
        if let Some((input, ld)) = a.try_strided_col_major() {
            copy_lower_strided::<false>(input, ld, work_active, n, par)?;
        } else if let Some((input, ld)) = a.try_strided_row_major() {
            copy_lower_strided::<true>(input, ld, work_active, n, par)?;
        } else {
            for j in 0..n {
                work_active[j * ld_eff + j] = a[(j, j)];
                for i in (j + 1)..n {
                    work_active[j * ld_eff + i] = symmetric_avg(a[(i, j)], a[(j, i)]);
                }
            }
        }
    } else {
        const STRIPE: usize = 32;
        for start in (0..n).step_by(STRIPE) {
            let end = n.min(start + STRIPE);
            for j in 0..end {
                if j >= start {
                    work_active[j * ld_eff + j] = scale_by_pow2_exp(a[(j, j)], global_shift);
                }
                for i in start.max(j + 1)..end {
                    work_active[j * ld_eff + i] = if global_shift > 0 {
                        0.5 * (scale_by_pow2_exp(a[(i, j)], global_shift)
                            + scale_by_pow2_exp(a[(j, i)], global_shift))
                    } else {
                        scale_by_pow2_exp(symmetric_avg(a[(i, j)], a[(j, i)]), global_shift)
                    };
                }
            }
        }
    }

    let tridiagonal_input = sbr_band.is_some() && is_tridiagonal_lower(work_active, ld_eff, n);
    let work_mat = MatMut::from_strided_slice_mut(work_active, n, n, 1, ld_eff)?;
    let e = &mut e_buf[..n - 1];
    if let Some(b) = sbr_band {
        let (ab, sbr_frame) = scratch.reborrow().try_alloc::<f64>(2 * b * n)?;
        sbr::sy2sb_with_frame(work_mat, ab, None, b, par, sbr_frame).map_err(internal_error)?;
        sbr::sb2st_in_place(ab, n, b, d_buf, e, None, par).map_err(internal_error)?;
        if tridiagonal_input {
            global_shift = scaling.restore_pairs(d_buf, e, &[]);
        }
    } else {
        let (taus, f_t1) = scratch
            .reborrow()
            .try_alloc::<f64>(n.saturating_sub(2).max(1))?;
        let (w_store, f_t2) = f_t1.try_alloc::<f64>(n * SYMEIG_NB)?;
        let (p_buf, trd_frame) = f_t2.try_alloc::<f64>(n)?;
        let taus_active = &mut taus[..n.saturating_sub(2)];
        tridiag::tridiag_reduce_par_with_frame(
            work_mat,
            d_buf,
            e,
            taus_active,
            w_store,
            p_buf,
            par,
            trd_frame,
        )
        .map_err(internal_error)?;
        global_shift = scaling.restore_pairs(d_buf, e, taus_active);
    }

    if n >= SYMEIG_DC_THRESHOLD && !scaling.use_qr() {
        sbr::tridiag_eig_dc_values_only(d_buf, e, par, scratch.reborrow())
            .map_err(internal_error)?;
    } else {
        let empty_q = MatMut::from_col_major_slice_mut(&mut [], 0, 0)?;
        tridiag_eig_qr(d_buf, e, empty_q).map_err(internal_error)?;
    }

    if scaling.restore(d_buf, global_shift, scratch.reborrow())? {
        let retained = d_buf.iter().filter(|&&value| value != 0.0).count();
        crate::spectral_rank::check_rank(a, true, retained, &mut work_slice[..n * n], e_buf)?;
    }

    out_eigenvalues.copy_from_slice(d_buf);
    Ok(())
}

#[cfg(test)]
mod tests {
    use linearspan_blas::gemm;
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace, frobenius_norm};

    use super::tridiag::{
        SYMEIG_NB, accumulate_tridiag_q_in_place, tridiag_reduce_in_place,
        tridiag_unblocked_col_major,
    };
    use super::{GenSymEig, SymEig, SymEigBuffer, tridiag_eig_qr};

    #[test]
    fn ordinary_pair_uses_both_triangles_at_rounding_boundaries() {
        let tiny = f64::from_bits(1);
        let big = f64::MAX;
        let lead = 2_f64.powi(1023);
        let mut out = SymEigBuffer::default();
        let mut ws = Workspace::new();
        let k = 2_f64.powi(27) + 1.;
        let diag = 2. * (k * k - 1.) * tiny;
        // Even for an exactly symmetric pair, rounding the scaled
        // small root before restoring units can discard its sign.
        // In units of tiny, P(-1/2) = -3/4 for the first pair.
        for (entries, values) in [
            ([diag, k * tiny, k * tiny, 0.], [-tiny, diag]),
            ([1., 2., 2_f64.powi(-60), 1.], [-2_f64.powi(-61), 2.]),
            ([1., 2., 2_f64.powi(-500), 1.], [-2_f64.powi(-501), 2.]),
            ([1., 2., 3. * tiny, 1.], [-2. * tiny, 2.]),
            ([1., 2., 0., 1.], [0., 2.]),
            ([lead, 2_f64.powi(-25), -tiny, tiny], [tiny, lead]),
            ([big, 2_f64.powi(971), -1., big], [big, big]),
        ] {
            let a = MatRef::from_row_major_slice(&entries, 2, 2).unwrap();
            let owned = SymEig::factor(a).unwrap();
            assert_eq!(owned.eigenvalues(), values);
            let f = SymEig::factor_into(a.transpose(), Par::Threads(4), &mut out, &mut ws).unwrap();
            for (j, value) in values.into_iter().enumerate() {
                assert_eq!(f.eigenvalues()[j].to_bits(), value.to_bits());
                for i in 0..2 {
                    assert_eq!(
                        owned.eigenvectors()[(i, j)].to_bits(),
                        f.eigenvectors()[(i, j)].to_bits()
                    );
                }
            }
        }
        for entries in [
            [1., 2., tiny, 1.],
            [lead.next_up(), 2_f64.powi(-25), 2_f64.powi(-78), tiny],
            [
                big,
                2_f64.powi(998),
                -1.25 * 2_f64.powi(944),
                2_f64.powi(971),
            ],
        ] {
            let a = MatRef::from_row_major_slice(&entries, 2, 2).unwrap();
            assert!(matches!(
                SymEig::factor_into(a, Par::Seq, &mut out, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
        }
    }

    #[test]
    fn diagonal_spectrum_preserves_extremes_and_checks_both_triangles() {
        let u = f64::from_bits(1);
        let values = [f64::MAX, -0.0, u, -f64::MAX];
        for (rs, cs) in [(1, 4), (4, 1), (2, 9)] {
            let mut storage = [f64::NAN; 34];
            for j in 0..4 {
                for i in 0..4 {
                    storage[i * rs + j * cs] = if i == j { values[i] } else { -0.0 };
                }
            }
            let view = MatRef::from_strided_slice(&storage, 4, 4, rs, cs).unwrap();
            let f = SymEig::factor_with_par(view, Par::Seq).unwrap();
            for (j, i) in [3, 1, 2, 0].into_iter().enumerate() {
                assert_eq!(f.eigenvalues()[j].to_bits(), (values[i] + 0.0).to_bits());
                assert_eq!(f.eigenvectors()[(i, j)], 1.0);
            }
            for idx in [3 * rs, 3 * cs] {
                storage[idx] = u;
                let view = MatRef::from_strided_slice(&storage, 4, 4, rs, cs).unwrap();
                assert!(!super::is_diagonal(view));
                storage[idx] = -0.0;
            }
        }
    }

    #[test]
    fn reused_spectrum_matches_owned_after_deflation_and_failure() {
        let mut out = SymEigBuffer::default();
        let mut ws = Workspace::new();
        let u = f64::from_bits(1);
        for bad in [
            Mat::from_fn(2, 2, |i, j| if i + j == 0 { 2.0 * u } else { u }),
            Mat::from_fn(2, 2, |_, _| f64::MAX),
            Mat::from_fn(131, 131, |_, _| f64::MAX),
        ] {
            assert!(matches!(
                SymEig::factor_into(bad.as_ref(), Par::Seq, &mut out, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
            let n = bad.nrows();
            let identity = Mat::identity(n, n);
            let f = SymEig::factor_into(identity.as_ref(), Par::Seq, &mut out, &mut ws).unwrap();
            assert!(f.eigenvalues().iter().all(|&x| x == 1.0));
            assert_eq!(
                f.eigenvectors().as_storage_slice(),
                identity.as_ref().as_storage_slice()
            );
        }
        for (n, par) in [
            (2, Par::Seq),
            (33, Par::Seq),
            (128, Par::Seq),
            (257, Par::Threads(4)),
            (1, Par::Seq),
        ] {
            let dense = Mat::from_fn_row_major(n, n, |i, j| {
                let x = (i * 557 + j * 139 + i * j * 257 + 1) % 1021;
                (x as f64 - 510.0) / 1024.0
            });
            let repeated = Mat::from_fn(n, n, |i, j| match i.abs_diff(j) {
                0 => 2.0,
                1 if i.min(j) % 13 != 12 => -1.0,
                _ => 0.0,
            });
            let zero = Mat::<f64>::zeros(n, n);
            for a in [&zero, &dense, &repeated, &dense, &zero] {
                let owned = SymEig::factor_with_par(a.as_ref(), par).unwrap();
                let cap = ws.capacity_bytes() / 8;
                if cap > 0 {
                    ws.try_alloc::<f64>(cap).unwrap().0.fill(f64::NAN);
                }
                let f = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
                ws.reset();
                for (&x, &y) in f.eigenvalues().iter().zip(owned.eigenvalues()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                for j in 0..n {
                    for i in 0..n {
                        assert_eq!(
                            f.eigenvectors()[(i, j)].to_bits(),
                            owned.eigenvectors()[(i, j)].to_bits()
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_input_keeps_global_indices_extrema_and_triangle_bits() {
        let n = super::tridiag::PARALLEL_COPY_MIN + 3;
        let mut a = Mat::from_fn(n, n, |i, j| ((i + n * j) % 257) as f64 - 128.);
        a[(1, n - 1)] = f64::from_bits(1);
        a[(2, n / 2)] = -f64::MAX;
        a[(8, 6)] = -0.0;
        a[(6, 8)] = 0.0;
        let a_rm = a.to_row_major();
        let input_cm = a.try_as_col_major_slice().unwrap();
        let input_rm = a_rm.try_as_row_major_slice().unwrap();
        for workers in [2, 3, 4, 8] {
            let par = Par::Threads(workers);
            assert_eq!(
                super::check_input(a.as_ref(), par).unwrap(),
                Some((f64::from_bits(1), f64::MAX))
            );
            assert_eq!(
                super::check_input(a_rm.as_ref(), par).unwrap(),
                Some((f64::from_bits(1), f64::MAX))
            );
            let mut out_cm = vec![f64::NAN; n * n];
            let mut out_rm = vec![f64::NAN; n * n];
            super::copy_lower_strided::<false>(input_cm, n, &mut out_cm, n, par).unwrap();
            super::copy_lower_strided::<true>(input_rm, n, &mut out_rm, n, par).unwrap();
            for j in 0..n {
                for i in 0..j {
                    assert!(out_cm[j * n + i].is_nan());
                    assert!(out_rm[j * n + i].is_nan());
                }
                for i in j..n {
                    let want = super::symmetric_avg(a[(i, j)], a[(j, i)]).to_bits();
                    assert_eq!(out_cm[j * n + i].to_bits(), want);
                    assert_eq!(out_rm[j * n + i].to_bits(), want);
                }
            }
        }
        let j = n / 2 + 3;
        a[(n - 1, j)] = f64::INFINITY;
        a[(0, n - 1)] = f64::NAN;
        let a_rm_bad = a.to_row_major();
        for bad in [a.as_ref(), a_rm_bad.as_ref()] {
            assert_eq!(
                super::check_input(bad, Par::Threads(4)),
                Err(Error::NonFiniteInput {
                    name: "a".to_owned(),
                    index: j * n + n - 1
                })
            );
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn odd_split_and_wy_slabs_reuse_zero_warmup_with_serial_bits() {
        check_wy_reuse(super::PARALLEL_BASIS_MIN + 1, Par::Threads(3));
        check_wy_reuse(super::SYMEIG_DC_THRESHOLD + 1, Par::Threads(4));
        check_wy_reuse(super::tridiag::PARALLEL_SYMV_MIN + 3, Par::Threads(4));
    }

    #[cfg(feature = "rayon")]
    fn check_wy_reuse(n: usize, par: Par) {
        let mut ws = Workspace::new();
        let mut out = SymEigBuffer::default();
        SymEig::factor_into(Mat::zeros(n, n).as_ref(), par, &mut out, &mut ws).unwrap();
        let bytes = ws.capacity_bytes();
        ws.try_alloc::<f64>(bytes / 8).unwrap().0.fill(f64::NAN);
        let a = Mat::from_fn(n, n, |i, j| {
            let entry = (i.min(j) * 41 + i.max(j) * 11 + i * j) % 997;
            (entry as f64 - 498.0) / 512.0
        });
        let seq = SymEig::factor_with_par(a.as_ref(), Par::Seq).unwrap();
        let threaded = SymEig::factor_into(a.as_ref(), par, &mut out, &mut ws).unwrap();
        assert_eq!(ws.capacity_bytes(), bytes);
        for (x, y) in [
            (seq.eigenvalues(), threaded.eigenvalues()),
            (
                seq.eigenvectors().as_storage_slice(),
                threaded.eigenvectors().as_storage_slice(),
            ),
        ] {
            assert_eq!(x.len(), y.len());
            for (&lhs, &rhs) in x.iter().zip(y) {
                assert_eq!(lhs.to_bits(), rhs.to_bits());
            }
        }
    }

    fn assert_bitwise_symmetric(m: MatRef<'_, f64>) {
        assert_eq!(m.nrows(), m.ncols());
        for j in 0..m.ncols() {
            for i in (j + 1)..m.nrows() {
                assert_eq!(
                    m[(i, j)].to_bits(),
                    m[(j, i)].to_bits(),
                    "asymmetry at ({i}, {j})"
                );
            }
        }
    }

    fn verify_symeig_invariants(a_sym: MatRef<'_, f64>, eig: &SymEig, tol: f64) {
        let n = a_sym.nrows();
        assert_eq!(eig.len(), n);
        assert!(!eig.is_empty());

        // Strictly ascending eigenvalues.
        let evals = eig.eigenvalues();
        for k in 0..n.saturating_sub(1) {
            assert!(
                evals[k] <= evals[k + 1],
                "eigenvalues not ascending at {k}: {} > {}",
                evals[k],
                evals[k + 1]
            );
        }

        // Orthonormality ||Q^T Q - I||_F <= tol.
        let q = eig.eigenvectors();
        let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
        let ortho_diff = Mat::from_fn(n, n, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 });
        let ortho_err = frobenius_norm(ortho_diff.as_ref()).unwrap();
        assert!(
            ortho_err <= tol,
            "n={n}: ||Q^T Q - I||_F = {ortho_err:.3e} > {tol:.3e}"
        );

        // Backward reconstruction ||A - Q Lambda Q^T||_F / max(||A||_F, 1) <= tol.
        let a_norm = frobenius_norm(a_sym).unwrap();
        if a_norm > 0.0 {
            let q_lam = Mat::from_fn(n, n, |i, j| q[(i, j)] * evals[j]);
            let recon = gemm(q_lam.as_ref(), q.transpose(), Par::Seq).unwrap();
            let diff = Mat::from_fn(n, n, |i, j| a_sym[(i, j)] - recon[(i, j)]);
            let rel_err = frobenius_norm(diff.as_ref()).unwrap() / a_norm;
            assert!(
                rel_err <= tol,
                "n={n}: ||A - Q L Q^T||_F / ||A||_F = {rel_err:.3e} > {tol:.3e}"
            );
        }
    }

    #[test]
    fn symeig_handles_1x1_2x2_zero_diagonal_and_wilkinson_clustered_spectra() {
        // n = 1
        let a1 = Mat::from_row_major_slice(&[-3.75], 1, 1).unwrap();
        let e1 = SymEig::factor(a1.as_ref()).unwrap();
        assert_eq!(e1.eigenvalues(), &[-3.75]);
        assert_eq!(e1.eigenvectors()[(0, 0)], 1.0);

        // n = 2 (symmetric + asymmetric off-diagonal symmetrized)
        let a2 = Mat::from_row_major_slice(&[1.0, 2.5, 1.5, 1.0], 2, 2).unwrap();
        let e2 = SymEig::factor(a2.as_ref()).unwrap();
        assert!((e2.eigenvalues()[0] - (-1.0)).abs() <= 1e-14);
        assert!((e2.eigenvalues()[1] - 3.0).abs() <= 1e-14);
        let a2_sym = Mat::from_row_major_slice(&[1.0, 2.0, 2.0, 1.0], 2, 2).unwrap();
        verify_symeig_invariants(a2_sym.as_ref(), &e2, 1e-14);

        // Zero matrix
        let z5 = Mat::<f64>::zeros(5, 5);
        let ez = SymEig::factor(z5.as_ref()).unwrap();
        assert_eq!(ez.eigenvalues(), &[0.0; 5]);
        verify_symeig_invariants(z5.as_ref(), &ez, 1e-14);

        // Diagonal matrix with unordered negative, zero, and repeated entries
        let diag_vals = [5.0, -2.0, 0.0, 5.0, -2.0, 11.0, 0.0];
        let ad = Mat::from_fn(7, 7, |i, j| if i == j { diag_vals[i] } else { 0.0 });
        let ed = SymEig::factor(ad.as_ref()).unwrap();
        let mut expected = diag_vals;
        expected.sort_by(f64::total_cmp);
        for (got, exp) in ed.eigenvalues().iter().zip(expected.iter()) {
            assert!((got - exp).abs() <= 1e-14);
        }
        verify_symeig_invariants(ad.as_ref(), &ed, 1e-14);

        // Wilkinson W_21^+ tridiagonal matrix: famous nearly-degenerate pairs (differing by ~1e-14)
        let n_w = 21_usize;
        let mid = (n_w / 2) as f64;
        let w21 = Mat::from_fn(n_w, n_w, |i, j| {
            if i == j {
                (mid - (i as f64)).abs()
            } else if i.abs_diff(j) == 1 {
                1.0
            } else {
                0.0
            }
        });
        let ew = SymEig::factor(w21.as_ref()).unwrap();
        verify_symeig_invariants(w21.as_ref(), &ew, 1e-13);
        // Top two eigenvalues of W_21^+ are clustered around 10.746194182903393 and 10.746194182903322.
        assert!((ew.eigenvalues()[20] - 10.746_194_182_903_35).abs() <= 1e-12);
        assert!((ew.eigenvalues()[20] - ew.eigenvalues()[19]).abs() <= 1e-12);

        // Exact high-multiplicity repeated eigenvalues rotated by dense Householder similarity.
        let mult_eigs = [
            -3.0, -3.0, -3.0, -3.0, 0.0, 0.0, 0.0, 2.5, 2.5, 2.5, 2.5, 2.5, 7.0, 7.0, 7.0, 7.0,
        ];
        let n_m = mult_eigs.len();
        let u_vec: Vec<f64> = (0..n_m).map(|i| ((i + 1) as f64 * 0.73).sin()).collect();
        let u_norm_sq: f64 = u_vec.iter().map(|v| v * v).sum();
        let q_h = Mat::from_fn(n_m, n_m, |i, j| {
            (if i == j { 1.0 } else { 0.0 }) - 2.0 * u_vec[i] * u_vec[j] / u_norm_sq
        });
        let q_lam = Mat::from_fn(n_m, n_m, |i, j| q_h[(i, j)] * mult_eigs[j]);
        let a_rep = gemm(q_lam.as_ref(), q_h.as_ref().transpose(), Par::Seq).unwrap();
        let e_rep = SymEig::factor(a_rep.as_ref()).unwrap();
        verify_symeig_invariants(a_rep.as_ref(), &e_rep, 1e-13);
        for (&got, &exp) in e_rep.eigenvalues().iter().zip(mult_eigs.iter()) {
            assert!((got - exp).abs() <= 1e-13, "got={got}, exp={exp}");
        }
    }

    #[test]
    fn symeig_blocked_n80_matches_unblocked_and_satisfies_1e_13_accuracy_across_layouts() {
        for &n in &[
            20_usize,
            SYMEIG_NB + 2,
            80,
            3 * SYMEIG_NB,
            3 * SYMEIG_NB + 1,
        ] {
            let a_cm = Mat::from_fn(n, n, |i, j| {
                let lo = i.min(j);
                let hi = i.max(j);
                (((lo * 11 + hi * 17 + 5) % 37) as f64 - 18.0) * 0.15
                    + if i == j { (i as f64) * 0.25 } else { 0.0 }
            });
            let a_rm = a_cm.to_row_major();

            let eig_cm = SymEig::factor_with_par(a_cm.as_ref(), Par::Seq).unwrap();
            let eig_rm = SymEig::factor_with_par(a_rm.as_ref(), Par::Seq).unwrap();

            verify_symeig_invariants(a_cm.as_ref(), &eig_cm, 1e-13);
            verify_symeig_invariants(a_cm.as_ref(), &eig_rm, 1e-13);

            for k in 0..n {
                assert!(
                    (eig_cm.eigenvalues()[k] - eig_rm.eigenvalues()[k]).abs() <= 1e-12,
                    "n={n}, k={k}: cm vs rm mismatch"
                );
            }

            // Direct differential parity between blocked `dsytrd` (n = 80) and pure unblocked `dsytd2`.
            if n == 80 {
                let mut a_blk = a_cm.clone();
                let mut d_blk = vec![0.0; n];
                let mut e_blk = vec![0.0; n - 1];
                let mut taus_blk = vec![0.0; n - 2];
                let mut ws = Workspace::new();
                tridiag_reduce_in_place(
                    a_blk.as_mut(),
                    &mut d_blk,
                    &mut e_blk,
                    &mut taus_blk,
                    Par::Seq,
                    &mut ws,
                    Mat::zeros(n, n).as_mut(),
                )
                .unwrap();

                let mut a_unblk = a_cm.clone();
                let mut d_unblk = vec![0.0; n];
                let mut e_unblk = vec![0.0; n - 1];
                let mut taus_unblk = vec![0.0; n - 2];
                let mut work_p = vec![0.0; n];
                tridiag_unblocked_col_major(
                    a_unblk.as_mut(),
                    &mut d_unblk,
                    &mut e_unblk,
                    &mut taus_unblk,
                    &mut work_p,
                )
                .unwrap();

                for i in 0..n {
                    assert!(
                        (d_blk[i] - d_unblk[i]).abs() <= 1e-12,
                        "tridiag d[{i}] mismatch: {} vs {}",
                        d_blk[i],
                        d_unblk[i]
                    );
                }
                for i in 0..(n - 1) {
                    assert!(
                        (e_blk[i] - e_unblk[i]).abs() <= 1e-12,
                        "tridiag e[{i}] mismatch: {} vs {}",
                        e_blk[i],
                        e_unblk[i]
                    );
                }

                let mut q_unblk = Mat::<f64>::zeros(n, n);
                accumulate_tridiag_q_in_place(
                    a_unblk.as_ref(),
                    &taus_unblk,
                    q_unblk.as_mut(),
                    false,
                    Par::Seq,
                    &mut ws,
                    &mut Default::default(),
                )
                .unwrap();
                tridiag_eig_qr(&mut d_unblk, &mut e_unblk, q_unblk.as_mut()).unwrap();

                for (k, &du) in d_unblk.iter().enumerate() {
                    assert!(
                        (eig_cm.eigenvalues()[k] - du).abs() <= 1e-12,
                        "blocked vs unblocked eig[{k}] mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn symeig_handles_extreme_scales_subnormals_near_max_and_true_overflow() {
        let min_sub = f64::from_bits(1); // 2^-1074

        // Off-diagonal 2x2 [[0, c], [c, 0]] across [2^-1074, 1.2e308] (catches pre-EVD a+b overflow at 1.2e308).
        for &c in &[min_sub, 1e-300_f64, 1e-160, 1.0, 1e160, 1e300, 1.2e308] {
            let m = Mat::from_fn(2, 2, |i, j| if i == j { 0.0 } else { c });
            let eig = SymEig::factor(m.as_ref()).unwrap();
            let evals = eig.eigenvalues();
            if c == min_sub {
                assert_eq!(evals[0], -min_sub);
                assert_eq!(evals[1], min_sub);
            } else {
                assert!(((evals[0] + c) / c).abs() <= 1e-13, "c={c:e}: {evals:?}");
                assert!(((evals[1] - c) / c).abs() <= 1e-13, "c={c:e}: {evals:?}");
            }
            let q = eig.eigenvectors();
            let qtq = gemm(q.transpose(), q, Par::Seq).unwrap();
            let id_err = Mat::from_fn(2, 2, |i, j| qtq[(i, j)] - if i == j { 1.0 } else { 0.0 });
            assert!(frobenius_norm(id_err.as_ref()).unwrap() <= 1e-13);
            assert!((eig.effective_rank() - 2.0).abs() <= 1e-13);
        }

        // Multi-scale block-diagonal matrix diag(1e300, 1e-100) (400-order-of-magnitude spread!).
        let multi = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e-100], 2, 2).unwrap();
        let eig_multi = SymEig::factor(multi.as_ref()).unwrap();
        assert!(((eig_multi.eigenvalues()[0] - 1e-100) / 1e-100).abs() <= 1e-14);
        assert!(((eig_multi.eigenvalues()[1] - 1e300) / 1e300).abs() <= 1e-14);

        // Dyadic 0-ULP scale invariance of effective_rank & participation_ratio across 2^[-1020..1020].
        let s3 = 3.0_f64.sqrt();
        let s2 = 2.0_f64.sqrt();
        let s6 = 6.0_f64.sqrt();
        let q3 = Mat::from_row_major_slice(
            &[
                1.0 / s3,
                1.0 / s2,
                1.0 / s6,
                1.0 / s3,
                -1.0 / s2,
                1.0 / s6,
                1.0 / s3,
                0.0,
                -2.0 / s6,
            ],
            3,
            3,
        )
        .unwrap();
        let base_eigs = [1.5_f64, 2.0, 5.0];
        let base_a = Mat::from_fn(3, 3, |i, j| {
            (0..3).map(|k| q3[(i, k)] * base_eigs[k] * q3[(j, k)]).sum()
        });
        let eig_base = SymEig::factor(base_a.as_ref()).unwrap();
        let er_base = eig_base.effective_rank();
        let pr_base = eig_base.participation_ratio();

        for &pow in &[-1020_i32, -500, -100, 100, 500, 1020] {
            let scaled = Mat::from_fn(3, 3, |i, j| crate::scale_by_pow2_exp(base_a[(i, j)], pow));
            let eig_s = SymEig::factor(scaled.as_ref()).unwrap();
            assert_eq!(eig_s.effective_rank().to_bits(), er_base.to_bits());
            assert_eq!(eig_s.participation_ratio().to_bits(), pr_base.to_bits());
            for k in 0..3 {
                let expected = crate::scale_by_pow2_exp(eig_base.eigenvalues()[k], pow);
                assert!(((eig_s.eigenvalues()[k] - expected) / expected).abs() <= 1e-14);
            }
        }

        // True eigenvalue overflow (4 * 1e308 > f64::MAX) fails closed with NumericalInstability.
        let overflow_a = Mat::from_fn(4, 4, |_, _| 1.0e308);
        assert!(matches!(
            SymEig::factor(overflow_a.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn nearest_psd_covers_cholesky_fast_path_clip_path_bitwise_symmetry_and_near_max() {
        // 1. Correlated non-diagonally-dominant 24x24 SPD matrix: exercises Cholesky fast path
        //    (Gershgorin lower bound is negative due to off-diagonal correlation, Cholesky certifies SPD)
        //    and preserves exact symmetrized entries bitwise!
        let n = 24_usize;
        let mut spd_asym = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.0
            } else if i < j {
                0.35
            } else {
                0.45
            }
        });
        let expected_sym = Mat::<f64>::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.40 });
        let mut ws = Workspace::new();
        SymEig::nearest_psd_in_place(spd_asym.as_mut(), 1e-6, &mut ws).unwrap();
        assert_bitwise_symmetric(spd_asym.as_ref());
        for j in 0..n {
            for i in 0..n {
                assert_eq!(
                    spd_asym[(i, j)].to_bits(),
                    expected_sym[(i, j)].to_bits(),
                    "Cholesky SPD shortcut should preserve exact symmetrized entry at ({i}, {j})"
                );
            }
        }

        // 2. Indefinite 3x3 correlation-like matrix with negative eigenvalue -1.0 -> clipped to floor.
        let indef =
            Mat::from_row_major_slice(&[1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0], 3, 3)
                .unwrap();
        let floor = 1e-4;
        let psd = SymEig::nearest_psd(indef.as_ref(), floor).unwrap();
        assert_bitwise_symmetric(psd.as_ref());
        let eig_psd = SymEig::factor(psd.as_ref()).unwrap();
        assert!(eig_psd.eigenvalues()[0] >= floor - 1e-13);

        // Idempotence of nearest_psd(0.0).
        let psd0 = SymEig::nearest_psd(indef.as_ref(), 0.0).unwrap();
        let psd0_idem = SymEig::nearest_psd(psd0.as_ref(), 0.0).unwrap();
        let diff = Mat::from_fn(3, 3, |i, j| psd0[(i, j)] - psd0_idem[(i, j)]);
        assert!(frobenius_norm(diff.as_ref()).unwrap() <= 1e-13);

        // Subnormal nearest_psd & near-f64::MAX nearest_psd stay finite and bitwise symmetric.
        let min_sub = f64::from_bits(1);
        let sub_rot =
            Mat::from_row_major_slice(&[0.0, 6.0 * min_sub, 6.0 * min_sub, 0.0], 2, 2).unwrap();
        let psd_sub = SymEig::nearest_psd(sub_rot.as_ref(), 0.0).unwrap();
        assert_bitwise_symmetric(psd_sub.as_ref());
        for i in 0..2 {
            for j in 0..2 {
                assert!((psd_sub[(i, j)] - 3.0 * min_sub).abs() <= min_sub);
            }
        }

        let near_max = Mat::from_row_major_slice(&[2.0, 2.1, 2.1, 3.0], 2, 2).unwrap();
        let psd_max = SymEig::nearest_psd(near_max.as_ref(), f64::MAX).unwrap();
        assert_bitwise_symmetric(psd_max.as_ref());
        for i in 0..2 {
            assert!(((psd_max[(i, i)] - f64::MAX) / f64::MAX).abs() <= 1e-14);
        }

        // Invalid min_eig rejected fail-closed.
        assert!(matches!(
            SymEig::nearest_psd(near_max.as_ref(), -1e-6),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            SymEig::nearest_psd(near_max.as_ref(), f64::NAN),
            Err(Error::NonFiniteInput { .. })
        ));

        // Adversarial multi-scale indefinite 5x5 (`A[0,0] = 2^1000`, trailing 4x4 equicorrelated
        // block with diagonal `2^-74`, off-diagonal `-0.45 * 2^-74`, true `lambda_min = -0.35 * 2^-74 < 0`):
        // Gershgorin/Cholesky shortcut must NOT false-certify via subnormal off-diagonal flush, and
        // clipped reconstruction must preserve BOTH `2^1000` and `1.45 * 2^-74` positive modes!
        let p_hi = crate::pow2_f64(1000);
        let p_lo = crate::pow2_f64(-74);
        let a_ms = Mat::from_fn(5, 5, |i, j| {
            if i == 0 && j == 0 {
                p_hi
            } else if i == 0 || j == 0 {
                0.0
            } else if i == j {
                p_lo
            } else {
                -0.45 * p_lo
            }
        });
        let psd_ms = SymEig::nearest_psd(a_ms.as_ref(), 0.0).unwrap();
        assert_bitwise_symmetric(psd_ms.as_ref());
        assert!(((psd_ms[(0, 0)] - p_hi) / p_hi).abs() <= 1e-13);
        let blk4 = psd_ms
            .as_ref()
            .submatrix(1, 1, 4, 4)
            .unwrap()
            .to_owned_mat();
        let eig_blk4 = SymEig::factor(blk4.as_ref()).unwrap();
        assert!(
            eig_blk4.eigenvalues()[0].abs() <= 1e-13 * p_lo,
            "negative mode was not clipped: {}",
            eig_blk4.eigenvalues()[0]
        );
        for k in 1..4 {
            let expected = 1.45 * p_lo;
            assert!(
                ((eig_blk4.eigenvalues()[k] - expected) / expected).abs() <= 1e-13,
                "mode {k} lost: got {}, expected {expected}",
                eig_blk4.eigenvalues()[k]
            );
        }

        // 600-decade `nearest_psd` & `project_psd` on `diag(-1.0, 1e300, 1e-300)` preserve `1e-300`!
        let diag600_indef =
            Mat::from_row_major_slice(&[-1.0, 0.0, 0.0, 0.0, 1e300, 0.0, 0.0, 0.0, 1e-300], 3, 3)
                .unwrap();
        let near600 = SymEig::nearest_psd(diag600_indef.as_ref(), 0.0).unwrap();
        let proj600 = SymEig::factor(diag600_indef.as_ref())
            .unwrap()
            .project_psd(0.0)
            .unwrap();
        for m600 in [&near600, &proj600] {
            assert_bitwise_symmetric(m600.as_ref());
            assert_eq!(m600[(0, 0)], 0.0);
            assert!(((m600[(1, 1)] - 1e300) / 1e300).abs() <= 1e-13);
            assert!(((m600[(2, 2)] - 1e-300) / 1e-300).abs() <= 1e-13);
        }
    }

    #[test]
    fn sqrt_psd_inv_sqrt_psd_psd_pinv_effective_rank_and_participation_ratio() {
        // Rank-2 PSD 3x3 matrix with eigenvalues [0.0, 4.0, 9.0].
        let q = Mat::from_row_major_slice(
            &[
                1.0 / 3.0,
                2.0 / 3.0,
                2.0 / 3.0,
                2.0 / 3.0,
                1.0 / 3.0,
                -2.0 / 3.0,
                2.0 / 3.0,
                -2.0 / 3.0,
                1.0 / 3.0,
            ],
            3,
            3,
        )
        .unwrap();
        let lams = [0.0_f64, 4.0, 9.0];
        let a = Mat::from_fn(3, 3, |i, j| {
            (0..3).map(|k| q[(i, k)] * lams[k] * q[(j, k)]).sum()
        });

        let eig = SymEig::factor(a.as_ref()).unwrap();
        let root = eig.sqrt_psd().unwrap();
        let inv_root = eig.inv_sqrt_psd(Some(1e-12)).unwrap();
        let (pinv, rank) = eig.psd_pinv_with_rank(Some(1e-12)).unwrap();

        assert_eq!(rank, 2);
        assert_bitwise_symmetric(root.as_ref());
        assert_bitwise_symmetric(inv_root.as_ref());
        assert_bitwise_symmetric(pinv.as_ref());

        // root * root == A
        let root_sq = gemm(root.as_ref(), root.as_ref(), Par::Seq).unwrap();
        let err_root = Mat::from_fn(3, 3, |i, j| root_sq[(i, j)] - a[(i, j)]);
        assert!(frobenius_norm(err_root.as_ref()).unwrap() <= 1e-13);

        // inv_root * inv_root == pinv
        let inv_root_sq = gemm(inv_root.as_ref(), inv_root.as_ref(), Par::Seq).unwrap();
        let err_inv = Mat::from_fn(3, 3, |i, j| inv_root_sq[(i, j)] - pinv[(i, j)]);
        assert!(frobenius_norm(err_inv.as_ref()).unwrap() <= 1e-13);

        // Moore-Penrose A * pinv * A == A and pinv * A * pinv == pinv.
        let ap = gemm(a.as_ref(), pinv.as_ref(), Par::Seq).unwrap();
        let apa = gemm(ap.as_ref(), a.as_ref(), Par::Seq).unwrap();
        let pap = gemm(pinv.as_ref(), ap.as_ref(), Par::Seq).unwrap();
        assert!(
            frobenius_norm(Mat::from_fn(3, 3, |i, j| apa[(i, j)] - a[(i, j)]).as_ref()).unwrap()
                <= 1e-12
        );
        assert!(
            frobenius_norm(Mat::from_fn(3, 3, |i, j| pap[(i, j)] - pinv[(i, j)]).as_ref()).unwrap()
                <= 1e-13
        );

        // Equicorrelated 5x5 matrix C(rho): participation_ratio == 5 / (1 + 4 * rho^2).
        let k = 5_usize;
        for rho in [0.0, 0.25, 0.5, 0.85, 1.0] {
            let c = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { rho });
            let ec = SymEig::factor(c.as_ref()).unwrap();
            let expected_pr = (k as f64) / (1.0 + ((k - 1) as f64) * rho * rho);
            assert!(
                (ec.participation_ratio() - expected_pr).abs() <= 1e-12,
                "rho={rho}: got {}, expected {expected_pr}",
                ec.participation_ratio()
            );
        }
        let e_zero = SymEig::factor(Mat::<f64>::zeros(3, 3).as_ref()).unwrap();
        assert_eq!(e_zero.effective_rank(), 0.0);
        assert_eq!(e_zero.participation_ratio(), 0.0);

        // Ultra-wide 600-decade spread `diag(1e300, 1e-300)` with `tol = Some(0.0)`:
        // symmetric factor splitting `L^{-1/2} * L^{-1/2}` preserves full 53-bit accuracy on BOTH modes!
        let wide_psd = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e-300], 2, 2).unwrap();
        let eig_wide = SymEig::factor(wide_psd.as_ref()).unwrap();
        let (pinv_wide, rank_wide) = eig_wide.psd_pinv_with_rank(Some(0.0)).unwrap();
        assert_eq!(rank_wide, 2);
        assert_bitwise_symmetric(pinv_wide.as_ref());
        assert!(((pinv_wide[(0, 0)] - 1e-300) / 1e-300).abs() <= 1e-13);
        assert!(((pinv_wide[(1, 1)] - 1e300) / 1e300).abs() <= 1e-13);

        let inv_sqrt_wide = eig_wide.inv_sqrt_psd(Some(0.0)).unwrap();
        assert_bitwise_symmetric(inv_sqrt_wide.as_ref());
        assert!(((inv_sqrt_wide[(0, 0)] - 1e-150) / 1e-150).abs() <= 1e-13);
        assert!(((inv_sqrt_wide[(1, 1)] - 1e150) / 1e150).abs() <= 1e-13);

        // Full IEEE-754 span `diag(1e308, f64::from_bits(1))` `sqrt_psd` preserves all 53 bits!
        let min_sub = f64::from_bits(1);
        let span_full = Mat::from_row_major_slice(&[1e308, 0.0, 0.0, min_sub], 2, 2).unwrap();
        let root_full = SymEig::factor(span_full.as_ref())
            .unwrap()
            .sqrt_psd()
            .unwrap();
        assert_bitwise_symmetric(root_full.as_ref());
        assert!(((root_full[(0, 0)] - 1e154) / 1e154).abs() <= 1e-13);
        let expected_sub_root = min_sub.sqrt();
        assert!(
            ((root_full[(1, 1)] - expected_sub_root) / expected_sub_root).abs() <= 1e-14,
            "got {}, expected {expected_sub_root}",
            root_full[(1, 1)]
        );
    }

    #[test]
    fn gen_sym_eig_retains_half_subnormal_entries_in_both_triangles() {
        let mu = f64::from_bits(1);
        let unit = [1., 0., 0., 1.];
        let tiny = |x: [f64; 4]| Mat::from_row_major_slice(&x.map(|v| v * mu), 2, 2).unwrap();
        for (a, b, expected) in [
            ([0., 1., 0., 0.], unit, [-0.5, 0.5]),
            ([0., 1., -2., 0.], unit, [-0.5, 0.5]),
            (unit, [1., 0., 1., 1.], [2. / 3., 2.]),
            // Rounding 1.5 mu to 2 mu would make this SPD matrix singular.
            (unit, [2., 3., 0., 2.], [2. / 7., 2.]),
        ] {
            let eig = GenSymEig::factor(tiny(a).as_ref(), tiny(b).as_ref()).unwrap();
            // Check the equations in units of mu to avoid rounding the oracle.
            let v = |i, j| eig.eigenvectors()[(i, j)] * mu.sqrt();
            for (j, lambda) in expected.into_iter().enumerate() {
                assert!((eig.eigenvalues()[j] - lambda).abs() < 1e-14);
                let apply = |m: [f64; 4], i| m[3 * i] * v(i, j) + 0.5 * (m[1] + m[2]) * v(1 - i, j);
                for i in 0..2 {
                    assert!((apply(a, i) - lambda * apply(b, i)).abs() < 1e-14);
                    let gram = v(0, i) * apply(b, 0) + v(1, i) * apply(b, 1);
                    assert!((gram - f64::from(i == j)).abs() < 1e-14);
                }
            }
        }

        // The rounded off-diagonal 2 mu would hide a negative determinant.
        assert!(matches!(
            GenSymEig::factor(tiny(unit).as_ref(), tiny([1., 5., 0., 5.]).as_ref()),
            Err(Error::NotPositiveDefinite { .. })
        ));
        assert!(matches!(
            GenSymEig::factor(
                tiny([0., 1., 0., 0.]).as_ref(),
                Mat::identity(2, 2).as_ref()
            ),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn gen_sym_eig_cancels_before_scaling_and_preserves_both_endpoints() {
        let mu = f64::from_bits(1);
        let matrix = |x: [f64; 4]| Mat::from_row_major_slice(&x, 2, 2).unwrap();
        let cancelling = matrix([mu, f64::MAX, -f64::MAX, mu]);
        let eig = GenSymEig::factor(cancelling.as_ref(), cancelling.as_ref()).unwrap();
        assert_eq!(eig.eigenvalues(), &[1., 1.]);

        let wide = matrix([f64::MAX, 0., 0., mu]);
        let eig = GenSymEig::factor(wide.as_ref(), Mat::identity(2, 2).as_ref()).unwrap();
        assert_eq!(eig.eigenvalues(), &[mu, f64::MAX]);
    }

    #[test]
    fn gen_sym_eig_rounds_diagonal_quotients_once_and_checks_b_first() {
        let mu = f64::from_bits(1);
        let big = f64::MAX;
        let diagonal = |x, y| Mat::from_row_major_slice(&[x, big, -big, y], 2, 2).unwrap();
        let a = diagonal(big, mu);
        for b in [diagonal(2., 2.), diagonal(3., 3.), diagonal(mu, 1.)] {
            assert!(matches!(
                GenSymEig::factor(a.as_ref(), b.as_ref()),
                Err(Error::NumericalInstability { .. })
            ));
        }
        assert!(matches!(
            GenSymEig::factor(a.as_ref(), diagonal(mu, 0.).as_ref()),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));
        let b = diagonal(big, 2.0_f64.next_down());
        let eig = GenSymEig::factor(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(eig.eigenvalues(), &[mu, 1.]);
        assert_eq!(eig.eigenvectors()[(1, 0)], b[(1, 1)].sqrt().recip());
        assert_eq!(eig.eigenvectors()[(0, 1)], big.sqrt().recip());

        // A non-diagonal A still needs the full congruence reduction.
        let a = Mat::from_row_major_slice(&[0., mu, 0., 0.], 2, 2).unwrap();
        let eig = GenSymEig::factor(a.as_ref(), diagonal(mu, mu).as_ref()).unwrap();
        assert_eq!(eig.eigenvalues(), &[-0.5, 0.5]);
    }

    #[test]
    fn gen_sym_eig_verifies_b_orthonormality_residual_extreme_scales_and_rejects_non_spd_b() {
        for &n in &[1_usize, 5, 24] {
            let a = Mat::from_fn(n, n, |i, j| {
                let lo = i.min(j);
                let hi = i.max(j);
                (((lo * 7 + hi * 13 + 2) % 23) as f64 - 11.0) * 0.3
            });
            let g = Mat::from_fn(n, n, |i, j| {
                (((i * 5 + j * 11 + 1) % 19) as f64 - 9.0) * 0.1
            });
            let mut b = gemm(g.as_ref(), g.as_ref().transpose(), Par::Seq).unwrap();
            for i in 0..n {
                b[(i, i)] += 2.0 + (i as f64) * 0.15;
            }

            let geig = GenSymEig::factor(a.as_ref(), b.as_ref()).unwrap();
            assert_eq!(geig.len(), n);
            assert!(!geig.is_empty());

            let evals = geig.eigenvalues();
            for k in 0..n.saturating_sub(1) {
                assert!(evals[k] <= evals[k + 1]);
            }

            let v = geig.eigenvectors();
            // Verify ||V^T B V - I||_F <= 1e-12.
            let bv = gemm(b.as_ref(), v, Par::Seq).unwrap();
            let vtbv = gemm(v.transpose(), bv.as_ref(), Par::Seq).unwrap();
            let ortho_err = frobenius_norm(
                Mat::from_fn(n, n, |i, j| vtbv[(i, j)] - if i == j { 1.0 } else { 0.0 }).as_ref(),
            )
            .unwrap();
            assert!(
                ortho_err <= 1e-12,
                "n={n}: ||V^T B V - I||_F = {ortho_err:.3e}"
            );

            // Verify ||A V - B V Lambda||_F / max(||A||_F, 1) <= 1e-12.
            let av = gemm(a.as_ref(), v, Par::Seq).unwrap();
            let resid = Mat::from_fn(n, n, |i, j| av[(i, j)] - bv[(i, j)] * evals[j]);
            let a_norm = frobenius_norm(a.as_ref()).unwrap().max(1.0);
            let rel_resid = frobenius_norm(resid.as_ref()).unwrap() / a_norm;
            assert!(
                rel_resid <= 1e-12,
                "n={n}: ||A V - B V L||_F / ||A||_F = {rel_resid:.3e}"
            );
        }

        // Extreme-scale 1e-250 / 1e250 generalized problem (A and B both scaled by 1e-250 or 1e250).
        for &scale in &[1e-250_f64, 1e250_f64] {
            let a = Mat::from_row_major_slice(
                &[6.0 * scale, 2.0 * scale, 2.0 * scale, 3.0 * scale],
                2,
                2,
            )
            .unwrap();
            let b = Mat::from_row_major_slice(
                &[2.0 * scale, 0.5 * scale, 0.5 * scale, 1.5 * scale],
                2,
                2,
            )
            .unwrap();
            let ge = GenSymEig::factor(a.as_ref(), b.as_ref()).unwrap();
            let ge_ref = GenSymEig::factor(
                Mat::from_row_major_slice(&[6.0, 2.0, 2.0, 3.0], 2, 2)
                    .unwrap()
                    .as_ref(),
                Mat::from_row_major_slice(&[2.0, 0.5, 0.5, 1.5], 2, 2)
                    .unwrap()
                    .as_ref(),
            )
            .unwrap();
            for k in 0..2 {
                assert!(
                    (ge.eigenvalues()[k] - ge_ref.eigenvalues()[k]).abs() <= 1e-12,
                    "scale={scale:e}: eig[{k}] mismatch"
                );
            }
        }

        // Non-SPD `b` and mismatched shapes rejected fail-closed.
        let a2 = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 2.0], 2, 2).unwrap();
        let b_indef = Mat::from_row_major_slice(&[1.0, 3.0, 3.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            GenSymEig::factor(a2.as_ref(), b_indef.as_ref()),
            Err(Error::NotPositiveDefinite { .. })
        ));
        let b3 = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
        assert!(matches!(
            GenSymEig::factor(a2.as_ref(), b3.as_ref()),
            Err(Error::DimensionMismatch { .. })
        ));

        // 600-decade multi-scale `GenSymEig::factor(diag(1e300, 1e-300), I_2)` preserves both modes!
        let a_wide = Mat::from_row_major_slice(&[1e300, 0.0, 0.0, 1e-300], 2, 2).unwrap();
        let b_id2 = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
        let ge_wide = GenSymEig::factor(a_wide.as_ref(), b_id2.as_ref()).unwrap();
        assert!(((ge_wide.eigenvalues()[0] - 1e-300) / 1e-300).abs() <= 1e-13);
        assert!(((ge_wide.eigenvalues()[1] - 1e300) / 1e300).abs() <= 1e-13);

        // Unrepresentable generalized eigenvalue underflow (`1e-200 * I_2` vs `1e200 * I_2` -> `1e-400`)
        // fails closed with `Error::NumericalInstability` (while exact `A = 0` still succeeds).
        let a_tiny = Mat::from_row_major_slice(&[1e-200, 0.0, 0.0, 1e-200], 2, 2).unwrap();
        let b_huge = Mat::from_row_major_slice(&[1e200, 0.0, 0.0, 1e200], 2, 2).unwrap();
        assert!(matches!(
            GenSymEig::factor(a_tiny.as_ref(), b_huge.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
        let ge_zero = GenSymEig::factor(Mat::<f64>::zeros(2, 2).as_ref(), b_huge.as_ref()).unwrap();
        assert_eq!(ge_zero.eigenvalues(), &[0.0, 0.0]);
    }

    #[test]
    fn symeig_condition_number_spd_negdef_indefinite_singular_and_empty_edges() {
        let diag_mat = |vals: &[f64]| {
            let n = vals.len();
            Mat::from_fn(n, n, |i, j| if i == j { vals[i] } else { 0.0 })
        };

        // SPD, negative-definite, and indefinite invertible diagonal spectra
        // (including interior minimum-magnitude modes in sorted ascending eigenvalues).
        for (diag, expected) in [
            (&[2.0_f64, 6.0][..], 3.0_f64),
            (&[1.5, 4.5, 9.0][..], 6.0),
            (&[-2.0, -6.0][..], 3.0),
            (&[-12.0, -3.0, -4.0][..], 4.0),
            (&[-2.0, 3.0][..], 1.5),
            (&[-3.0, 3.0][..], 1.0),
            (&[-6.0, -0.5, 4.0][..], 12.0),
            (&[-7.0, 0.25, 5.0][..], 28.0),
            (&[5.25][..], 1.0),
            (&[-3.75][..], 1.0),
        ] {
            let a = diag_mat(diag);
            let eig = SymEig::factor(a.as_ref()).unwrap();
            let svd = crate::ThinSvd::factor_thin(a.as_ref()).unwrap();
            assert_eq!(eig.condition_number().to_bits(), expected.to_bits());
            assert!((eig.condition_number() - svd.condition_number()).abs() <= 1e-14 * expected);
        }

        // Singular symmetric matrices (endpoint zero, interior zero, signed -0.0, all-zero).
        for singular in [
            diag_mat(&[0.0]),
            diag_mat(&[0.0, 5.0]),
            diag_mat(&[-5.0, 0.0]),
            diag_mat(&[-5.0, 0.0, 3.0]),
            diag_mat(&[-5.0, -0.0, 3.0]),
            Mat::<f64>::zeros(4, 4),
        ] {
            let eig = SymEig::factor(singular.as_ref()).unwrap();
            let svd = crate::ThinSvd::factor_thin(singular.as_ref()).unwrap();
            assert_eq!(eig.condition_number(), f64::INFINITY);
            assert_eq!(svd.condition_number(), f64::INFINITY);
        }

        // 0x0 input parity with ThinSvd, plus empty (n == 0) and defensive non-finite states.
        let empty_mat = Mat::<f64>::zeros(0, 0);
        assert!(matches!(
            SymEig::factor(empty_mat.as_ref()),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            crate::ThinSvd::factor_thin(empty_mat.as_ref()),
            Err(Error::InvalidInput { .. })
        ));

        let empty_buf = SymEigBuffer::new();
        assert!(empty_buf.output.is_empty());
        assert_eq!(empty_buf.output.condition_number(), f64::INFINITY);

        for bad_eigs in [
            vec![1.0, f64::NAN],
            vec![f64::NEG_INFINITY, 2.0],
            vec![-2.0, f64::INFINITY],
            vec![-3.0, -0.0, 2.0],
        ] {
            let synthetic = SymEig {
                eigenvalues: bad_eigs,
                eigenvectors: Mat::default(),
            };
            assert_eq!(synthetic.condition_number(), f64::INFINITY);
        }
    }

    #[test]
    fn symeig_condition_number_extreme_scales_subnormals_and_overflow_boundary() {
        let min_sub = f64::from_bits(1); // 2^-1074
        let sub_16 = f64::from_bits(16); // 2^-1070

        // Subnormal SPD and indefinite pairs (`2^-1070 / 2^-1074 == 16.0` with 0-ULP exactness).
        for (a, b, expected) in [
            (min_sub, sub_16, 16.0_f64),
            (-sub_16, min_sub, 16.0),
            (-min_sub, -min_sub, 1.0),
            (-crate::pow2_f64(900), crate::pow2_f64(896), 16.0),
            (
                -crate::pow2_f64(-500),
                crate::pow2_f64(523),
                crate::pow2_f64(1023),
            ),
            (1.0, f64::MAX, f64::MAX),
            (-f64::MAX, 1.0, f64::MAX),
        ] {
            let m = Mat::from_row_major_slice(&[a, 0.0, 0.0, b], 2, 2).unwrap();
            let eig = SymEig::factor(m.as_ref()).unwrap();
            assert_eq!(eig.condition_number().to_bits(), expected.to_bits());
        }

        // Exact f64::MAX / 2^1024 overflow boundary:
        // `(1.5.next_down() * 2^1023) / 0.75 < 2^1024` stays finite, while `(1.5 * 2^1023) / 0.75 == 2^1024` -> +Inf.
        let near_cap = Mat::from_row_major_slice(
            &[0.75, 0.0, 0.0, 1.5_f64.next_down() * crate::pow2_f64(1023)],
            2,
            2,
        )
        .unwrap();
        let near_cap_cond = SymEig::factor(near_cap.as_ref())
            .unwrap()
            .condition_number();
        assert!(near_cap_cond.is_finite() && near_cap_cond > crate::pow2_f64(1023));

        for (a, b) in [
            (0.75, 1.5 * crate::pow2_f64(1023)),
            (-0.5, f64::MAX),
            (1e-300, 1e300),
            (-1e300, 1e-300),
            (min_sub, f64::MAX),
        ] {
            let m = Mat::from_row_major_slice(&[a, 0.0, 0.0, b], 2, 2).unwrap();
            let eig = SymEig::factor(m.as_ref()).unwrap();
            let svd = crate::ThinSvd::factor_thin(m.as_ref()).unwrap();
            assert_eq!(eig.condition_number(), f64::INFINITY);
            assert_eq!(svd.condition_number(), f64::INFINITY);
        }

        // 0-ULP dyadic scale invariance on diagonal spectra across 2^[-1020..1020].
        let base_diag =
            Mat::from_row_major_slice(&[-2.25, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 6.0], 3, 3)
                .unwrap();
        let cond_base = SymEig::factor(base_diag.as_ref())
            .unwrap()
            .condition_number();
        assert_eq!(cond_base, 8.0);
        for pow in [-1020_i32, -500, -100, 100, 500, 1020] {
            let scaled = Mat::from_fn(3, 3, |i, j| {
                crate::scale_by_pow2_exp(base_diag[(i, j)], pow)
            });
            let cond_scaled = SymEig::factor(scaled.as_ref()).unwrap().condition_number();
            assert_eq!(cond_scaled.to_bits(), cond_base.to_bits());
        }
    }

    #[test]
    fn symeig_condition_number_matches_thin_svd_and_symeig_buffer_new_reuses_cleanly() {
        let dense_from_spectrum = |spectrum: &[f64]| {
            let n = spectrum.len();
            let u: Vec<f64> = (0..n)
                .map(|i| ((i + 1) as f64 * 0.67 + 0.2).sin())
                .collect();
            let un2: f64 = u.iter().map(|x| x * x).sum();
            let q = Mat::from_fn(n, n, |i, j| f64::from(i == j) - 2.0 * u[i] * u[j] / un2);
            let q_lam = Mat::from_fn(n, n, |i, j| q[(i, j)] * spectrum[j]);
            gemm(q_lam.as_ref(), q.as_ref().transpose(), Par::Seq).unwrap()
        };

        let dc_indef: Vec<f64> = (0..132)
            .map(|i| {
                let k = i as f64 - 65.5;
                if k < 0.0 { k - 0.25 } else { k + 0.5 }
            })
            .collect();

        let mut buf = SymEigBuffer::new();
        assert!(format!("{buf:?}").contains("SymEigBuffer"));
        let mut ws = Workspace::new();

        for (spectrum, expected_cond) in [
            (vec![0.25_f64, 1.0, 3.5, 14.0], 56.0_f64),
            (vec![-25.0, -7.0, -1.5, -0.5], 50.0),
            (vec![-4.0, 0.125, 12.0], 96.0),
            (vec![-18.0, -2.5, -0.2, 1.7, 9.0], 90.0),
            (
                (0..35)
                    .map(|i| {
                        let v = (i as f64) - 16.0;
                        if v <= 0.0 { v - 0.5 } else { v + 0.25 }
                    })
                    .collect(),
                18.25 / 0.5,
            ),
            (dc_indef, 66.0 / 0.75),
        ] {
            let a = dense_from_spectrum(&spectrum);
            let eig = SymEig::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let reused = SymEig::factor_into(a.as_ref(), Par::Seq, &mut buf, &mut ws).unwrap();
            let svd = crate::ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();

            assert_eq!(
                reused.condition_number().to_bits(),
                eig.condition_number().to_bits()
            );
            let rel_expected = (eig.condition_number() - expected_cond).abs() / expected_cond;
            let rel_svd =
                (eig.condition_number() - svd.condition_number()).abs() / svd.condition_number();
            assert!(
                rel_expected <= 1e-11,
                "n={}: got {}, expected {expected_cond} (rel={rel_expected:e})",
                spectrum.len(),
                eig.condition_number()
            );
            assert!(
                rel_svd <= 1e-11,
                "n={}: SymEig cond {} vs ThinSvd cond {} (rel={rel_svd:e})",
                spectrum.len(),
                eig.condition_number(),
                svd.condition_number()
            );
        }

        // Ill-conditioned 8x8 Hilbert SPD matrix parity against ThinSvd.
        let h8 = Mat::from_fn(8, 8, |i, j| 1.0 / ((i + j + 1) as f64));
        let eig_h8 = SymEig::factor_into(h8.as_ref(), Par::Seq, &mut buf, &mut ws).unwrap();
        let svd_h8 = crate::ThinSvd::factor_thin(h8.as_ref()).unwrap();
        let rel_h8 = (eig_h8.condition_number() - svd_h8.condition_number()).abs()
            / svd_h8.condition_number();
        assert!(
            rel_h8 <= 1e-5,
            "Hilbert H_8: SymEig cond {:e} vs ThinSvd cond {:e} (rel={rel_h8:e})",
            eig_h8.condition_number(),
            svd_h8.condition_number()
        );
    }

    #[test]
    fn public_eigenvalues_only_wrappers_match_factor_and_fail_closed() {
        // Error semantics: empty, non-square, non-finite, and output length mismatch.
        let empty = Mat::<f64>::zeros(0, 0);
        assert!(matches!(
            SymEig::eigenvalues_only(empty.as_ref()),
            Err(Error::InvalidInput { .. })
        ));
        let rect = Mat::<f64>::zeros(3, 4);
        assert!(matches!(
            SymEig::eigenvalues_only(rect.as_ref()),
            Err(Error::DimensionMismatch {
                expected: 3,
                actual: 4,
                ..
            })
        ));
        assert_eq!(
            SymEig::eigenvalues_only_workspace_bytes(0, Par::Seq).unwrap(),
            0
        );
        assert_eq!(
            SymEig::eigenvalues_only_workspace_bytes(1, Par::Seq).unwrap(),
            0
        );

        for n in [1_usize, 2, 17, 130] {
            let a = Mat::from_fn(n, n, |i, j| {
                let lo = i.min(j);
                let hi = i.max(j);
                if i == j {
                    2.0 + (i as f64) * 0.1
                } else {
                    (((lo * 29 + hi * 13 + 3) % 71) as f64 - 35.0) * 0.02
                }
            });
            let full = SymEig::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let ev_auto = SymEig::eigenvalues_only(a.as_ref()).unwrap();
            let ev_seq = SymEig::eigenvalues_only_with_par(a.as_ref(), Par::Seq).unwrap();
            let ev_4t = SymEig::eigenvalues_only_with_par(a.as_ref(), Par::Threads(4)).unwrap();

            let bytes = SymEig::eigenvalues_only_workspace_bytes(n, Par::Seq).unwrap();
            let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
            let mut ev_into = vec![0.0_f64; n];
            let mut ev_into_par = vec![0.0_f64; n];
            SymEig::eigenvalues_only_into(a.as_ref(), &mut ev_into, &mut ws).unwrap();
            SymEig::eigenvalues_only_into_with_par(a.as_ref(), &mut ev_into_par, Par::Seq, &mut ws)
                .unwrap();

            for i in 0..n {
                assert!(
                    (ev_auto[i] - full.eigenvalues()[i]).abs()
                        <= 1e-12 * (1.0 + full.eigenvalues()[i].abs()),
                    "n={n} idx={i}: {} vs {}",
                    ev_auto[i],
                    full.eigenvalues()[i]
                );
                assert_eq!(ev_seq[i].to_bits(), ev_4t[i].to_bits());
                assert_eq!(ev_seq[i].to_bits(), ev_into[i].to_bits());
                assert_eq!(ev_seq[i].to_bits(), ev_into_par[i].to_bits());
            }
        }

        // Atomic output preservation on NaN and overflow.
        let mut bad = Mat::identity(4, 4);
        bad[(2, 1)] = f64::NAN;
        let sentinel = [42.0; 4];
        let mut out = sentinel;
        let mut ws = Workspace::new();
        assert!(matches!(
            SymEig::eigenvalues_only_into(bad.as_ref(), &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert_eq!(out, sentinel);

        let ovf = Mat::from_fn(2, 2, |_, _| f64::MAX);
        assert!(matches!(
            SymEig::eigenvalues_only_into(ovf.as_ref(), &mut out[..2], &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out, sentinel);

        // Regression test: exact 2x2 rounding-boundary & near-f64::MAX certification in
        // `solve_symmetric_pair_values_only` (without overflowing `2.0 * f64::MAX`).
        let big = f64::MAX;
        let max_entries = [big, 2_f64.powi(971), -1.0, big];
        let max_boundary = MatRef::from_row_major_slice(&max_entries, 2, 2).unwrap();
        let ev_max = SymEig::eigenvalues_only(max_boundary).unwrap();
        assert_eq!(ev_max, vec![big, big]);
        let neg_ovf = Mat::from_fn(2, 2, |_, _| -f64::MAX);
        assert!(matches!(
            SymEig::eigenvalues_only(neg_ovf.as_ref()),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn symeig_tls_budgets_stay_within_16_mib_for_512_and_1024_and_trim_oversize() {
        let cap = linearspan_core::arena::MAX_TLS_WORKSPACE_BYTES;
        assert_eq!(cap, 16 * 1024 * 1024);

        for n in [512_usize, 1024_usize] {
            for par in [Par::Seq, Par::Threads(4)] {
                let dc_bytes = super::dc::dc_ws_only_bytes(n, par).unwrap();
                let wy_bytes = super::tridiag::accumulate_tridiag_q_ws_bytes(n, par).unwrap();
                let vo_bytes = super::symeig_values_only_workspace_bytes(n, par).unwrap();
                assert!(
                    dc_bytes <= cap,
                    "n={n} par={par:?}: dc_ws_only_bytes={dc_bytes} > {cap}"
                );
                assert!(
                    wy_bytes <= cap,
                    "n={n} par={par:?}: accumulate_tridiag_q_ws_bytes={wy_bytes} > {cap}"
                );
                assert!(
                    vo_bytes <= cap,
                    "n={n} par={par:?}: values_only_ws_bytes={vo_bytes} > {cap}"
                );
            }
        }

        // `SymEigBuffer::trim_owned_scratch` retains 1024x1024 (`~8 MiB <= 16 MiB`) and
        // releases oversize buffers (`1500x1500` -> `~17.2 MiB > 16 MiB`) back to `0`.
        let mut buf = SymEigBuffer::new();
        buf.work = Mat::try_zeros(1024, 1024).unwrap();
        buf.off_diag = vec![0.0; 1024];
        buf.taus = vec![0.0; 1022];
        buf.trim_owned_scratch(cap);
        assert_eq!(buf.work.shape(), (1024, 1024));

        buf.work = Mat::try_zeros(1500, 1500).unwrap();
        buf.trim_owned_scratch(cap);
        assert_eq!(buf.work.shape(), (0, 0));
        assert_eq!(buf.off_diag.capacity(), 0);
        assert_eq!(buf.taus.capacity(), 0);
    }
}
