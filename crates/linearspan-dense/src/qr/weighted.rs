//! Reusable two-pass weighted Modified Gram-Schmidt (MGS2) orthonormal bases and projections.

use crate::qr_small::validate_tolerance;
use crate::reuse::reserve;
use crate::scaled::{Expansion, Scaled, ScaledScratch, sum_products, with_scaled};
use linearspan_blas::{
    axpy,
    blas1::{ordered_dot, with_fma},
};
use linearspan_core::{
    Col, Error, Mat, MatRef, Result, exact_pow2_scale, l2_norm, validate_finite_mat_named,
    validate_finite_slice_named, validate_non_empty_mat,
};

// The ordinary path only sees finite nonzero entries in [2^-128, 2^49).
// Even a 64-bit slice of triple products has headroom in that range.
#[inline(always)]
fn needs_scaling(v: f64) -> bool {
    let a = v.abs();
    (a != 0.0) & !((a >= crate::pow2_f64(-128)) & (a < crate::pow2_f64(49)))
}

#[inline]
fn extreme(x: &[f64]) -> bool {
    with_fma(
        #[inline(always)]
        || outside(x),
    )
}

#[inline(always)]
fn outside(x: &[f64]) -> bool {
    x.iter().fold(false, |any, &v| any | needs_scaling(v))
}

impl Scaled {
    fn checked(self) -> Result<f64> {
        let value = self.restore(0);
        if !value.is_finite() || (value == 0.0 && self.mant != 0.0) {
            return Err(Error::NumericalInstability {
                detail: "weighted MGS component is outside the representable range".to_owned(),
            });
        }
        Ok(value)
    }

    fn below_cutoff(self, tol: f64, original: Self) -> bool {
        if self.mant == 0.0 {
            return true;
        }
        let t = Self::new(tol, 0);
        let cutoff = Self::new(t.mant * original.mant, t.exp + original.exp);
        tol > 0.0 && (self.exp, self.mant) <= (cutoff.exp, cutoff.mant)
    }
}

fn weighted_products<'a, T: Into<Scaled> + Copy + 'a, U: Into<Scaled> + Copy + 'a>(
    weights: Option<&'a [f64]>,
    x: &'a [T],
    y: &'a [U],
) -> impl Iterator<Item = [Scaled; 3]> + Clone + 'a {
    x.iter()
        .zip(y)
        .enumerate()
        .map(move |(i, (&xi, &yi))| [weights.map_or(1.0, |w| w[i]).into(), xi.into(), yi.into()])
}

impl Expansion {
    fn times(&self, x: Scaled) -> impl Iterator<Item = [Scaled; 3]> + Clone {
        self.parts().iter().map(move |&p| [p, x, 1.0.into()])
    }
}

fn wide_build(
    w: Option<&[f64]>,
    x: &mut [f64],
    cols: &[f64],
    first: Option<&[f64]>,
    tol: f64,
) -> Result<bool> {
    let original = sum_products(weighted_products(w, x, x), None).sqrt();
    if original.mant == 0.0 {
        return Ok(false);
    }
    let mut v = Vec::new();
    reserve(&mut v, x.len())?;
    v.extend(x.iter().copied().map(Scaled::from));
    // The exact rank-one numerator already applies the idempotent projector.
    // Reapplying it to rounded coordinates can double an inactive-row update.
    let passes = if cols.len() == x.len() { 1 } else { 2 };
    for _ in 0..passes {
        for (j, q) in cols.chunks_exact(x.len()).enumerate() {
            let ray = if j == 0 { first.unwrap_or(q) } else { q };
            project_one(w, ray, &mut v, Ok)?;
        }
    }
    let norm = if cols.is_empty() {
        original
    } else {
        sum_products(weighted_products(w, &v, &v), None).sqrt()
    };
    if norm.below_cutoff(tol, original) {
        return Ok(false);
    }
    for (qi, vi) in x.iter_mut().zip(v) {
        *qi = vi.div(norm).checked()?;
    }
    Ok(true)
}

fn wide_project(
    w: Option<&[f64]>,
    q: &[f64],
    y: &mut [f64],
    scratch: Option<&ScaledScratch>,
) -> Result<()> {
    // For rank one, (I - P)^2 = I - P exactly. Reprojecting a rounded
    // intermediate would double some corrections on inactive observations.
    if q.len() == y.len() {
        return project_one(w, q, y, Scaled::checked);
    }
    let m = y.len();
    with_scaled(m, scratch, |v| {
        for (dest, &yi) in v.iter_mut().zip(y.iter()) {
            *dest = yi.into();
        }
        for _ in 0..2 {
            for col in q.chunks_exact(m) {
                project_one(w, col, v, Ok)?;
            }
        }
        // A basis spanning the support of W interpolates every active row.
        let interpolated = w.filter(|w| w.iter().filter(|&&wi| wi > 0.0).count() == q.len() / m);
        for (i, (yi, &vi)) in y.iter_mut().zip(v.iter()).enumerate() {
            *yi = if interpolated.is_some_and(|w| w[i] > 0.0) {
                0.0
            } else {
                vi.checked()?
            };
        }
        Ok(())
    })
}

// Compute (D*y_i - S*q_i) / D, with D = q^T W q and S = q^T W y.
// Forming S / D before subtraction can turn a representable residual
// into an enormous rounding artifact, or flush it to zero.
fn project_one<T: Into<Scaled> + Copy>(
    weights: Option<&[f64]>,
    q: &[f64],
    y: &mut [T],
    store: impl Fn(Scaled) -> Result<T>,
) -> Result<()> {
    let (n, numerator) = Expansion::sum(weighted_products(weights, q, y))?;
    if numerator.mant == 0.0 {
        return Ok(());
    }
    let (d, denominator) = Expansion::sum(weighted_products(weights, q, q))?;
    for (yi, &qi) in y.iter_mut().zip(q) {
        if qi != 0.0 {
            let residual = sum_products(d.times((*yi).into()).chain(n.times((-qi).into())), None);
            *yi = store(residual.div(denominator))?;
        }
    }
    Ok(())
}

#[inline]
fn project_unweighted(cols: &[f64], y: &mut [f64]) -> Result<()> {
    for _ in 0..2 {
        for q in cols.chunks_exact(y.len()) {
            let alpha = ordered_dot(q, y)?;
            if !alpha.is_finite() {
                return Err(invalid_coefficient());
            }
            axpy(-alpha, q, y)?;
        }
    }
    Ok(())
}

// Preserve the order of both MGS passes. During factorization even the last
// bit of a dot product can affect the rank cutoff, so use the serial chain.
// For ordinary, well-scaled projection use the four chains and separate tail
// of BLAS dot. Both variants round w_i*q_i before the fused multiply-add.
#[inline(always)]
fn weighted_dot<const SERIAL: bool>(w: &[f64], q: &[f64], v: &[f64]) -> f64 {
    let mut main = 0.0;
    let (w, q, v) = if SERIAL {
        (w, q, v)
    } else {
        let (wc, wr) = w.as_chunks::<4>();
        let (qc, qr) = q.as_chunks::<4>();
        let (vc, vr) = v.as_chunks::<4>();
        let mut sum = [0.0; 4];
        for ((wi, qi), vi) in wc.iter().zip(qc).zip(vc) {
            for k in 0..4 {
                sum[k] = (wi[k] * qi[k]).mul_add(vi[k], sum[k]);
            }
        }
        main = (sum[0] + sum[1]) + (sum[2] + sum[3]);
        (wr, qr, vr)
    };
    let mut tail = 0.0;
    for ((&wi, &qi), &vi) in w.iter().zip(q).zip(v) {
        tail = (wi * qi).mul_add(vi, tail);
    }
    if SERIAL {
        tail
    } else if v.is_empty() {
        main
    } else {
        main + tail
    }
}

#[inline(always)]
fn project_weighted<const SERIAL: bool>(w: &[f64], cols: &[f64], v: &mut [f64]) -> Result<()> {
    let m = v.len();
    let w = &w[..m];
    for _ in 0..2 {
        for q in cols.chunks_exact(m) {
            let alpha = weighted_dot::<SERIAL>(w, q, v);
            if !alpha.is_finite() {
                return Err(invalid_coefficient());
            }
            if alpha != 0.0 {
                for (&qi, vi) in q.iter().zip(v.iter_mut()) {
                    *vi = (-alpha).mul_add(qi, *vi);
                }
            }
        }
    }
    Ok(())
}

#[cold]
fn invalid_coefficient() -> Error {
    Error::NumericalInstability {
        detail: "WeightedMgsBasis projection coefficient became non-finite".to_owned(),
    }
}

#[inline(always)]
fn check_residuals(v: &[f64]) -> Result<()> {
    if !v.iter().fold(true, |ok, v| ok & v.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "WeightedMgsBasis projection produced non-finite residuals".to_owned(),
        });
    }
    Ok(())
}

// Keep the target in registers across successive columns on small panels.
// A range miss must leave the caller's output untouched for validation.
#[inline(always)]
fn project_short<const M: usize>(
    w: &[f64],
    cols: &[f64],
    src: Option<&[f64]>,
    y: &mut [f64],
) -> Result<bool> {
    let mut v = [0.0; M];
    v.copy_from_slice(src.unwrap_or(y));
    if outside(&v) {
        return Ok(false);
    }
    project_weighted::<false>(w, cols, &mut v)?;
    check_residuals(&v)?;
    y.copy_from_slice(&v);
    Ok(true)
}

// With ordinary x and w, nonzero sqrt(w)*x lies in [2^-192, 2^74).
// Squares, serial Neumaier corrections and even a 64-bit slice sum
// are normal or zero with or without the exact power-of-two shift.
// Recheck residuals, which can leave this range after subtraction.
#[inline(always)]
fn weighted_norm(roots: Option<&[f64]>, x: &[f64], residual: bool) -> f64 {
    let Some(w) = roots else { return l2_norm(x) };
    let scale = if residual && outside(x) {
        let mut max_term = 0.0;
        for (&wi, &xi) in w.iter().zip(x) {
            let t = wi * xi.abs();
            if !t.is_finite() {
                return f64::INFINITY;
            }
            if t > max_term {
                max_term = t;
            }
        }
        exact_pow2_scale(max_term)
    } else {
        1.0
    };
    let mut sum = 0.0;
    let mut comp = 0.0;
    for (&wi, &xi) in w.iter().zip(x) {
        let s = wi * xi;
        let s = if scale == 1.0 { s } else { s / scale };
        let sq = s * s;
        let t = sum + sq;
        let (hi, lo) = if sum >= sq { (sum, sq) } else { (sq, sum) };
        comp += (hi - t) + lo;
        sum = t;
    }
    (sum + comp).sqrt() * scale
}

#[cold]
fn invalid_norm(j: usize) -> Error {
    Error::NumericalInstability {
        detail: format!("WeightedMgsBasis::build normalization failed on column {j}"),
    }
}

#[cold]
fn rank_deficient_column(j: usize, ncols: usize, active: usize, rel_tol: f64) -> Error {
    Error::SingularMatrix {
        detail: format!(
            "WeightedMgsBasis::build_full_rank rejected column {j} of {ncols} as zero-norm or linearly dependent (active_support={active}, rel_tol={rel_tol:.3e})"
        ),
    }
}

// The returned flag indicates that this normalized column requires wide
// arithmetic in subsequent steps. None denotes a rejected column.
fn factor_column(
    weights: Option<&[f64]>,
    roots: Option<&[f64]>,
    cols: &[f64],
    v: &mut [f64],
    rel_tol: f64,
    j: usize,
) -> Result<Option<bool>> {
    with_fma(
        #[inline(always)]
        || {
            let original = weighted_norm(roots, v, false);
            if !original.is_finite() {
                return Err(invalid_norm(j));
            }
            if original == 0.0 {
                return Ok(None);
            }
            let residual = if cols.is_empty() {
                original
            } else {
                if let Some(w) = weights {
                    project_weighted::<true>(w, cols, v)?;
                } else {
                    project_unweighted(cols, v)?;
                }
                weighted_norm(roots, v, true)
            };
            if !residual.is_finite() {
                return Err(invalid_norm(j));
            }
            if residual <= rel_tol * original {
                return Ok(None);
            }

            let mut valid = true;
            let mut wide = false;
            for vi in v {
                let scaled = *vi / residual;
                valid &= scaled.is_finite() & ((scaled != 0.0) | (*vi == 0.0));
                wide |= needs_scaling(scaled);
                *vi = scaled;
            }
            if !valid {
                return Err(invalid_norm(j));
            }
            Ok(Some(wide))
        },
    )
}

/// Reusable two-pass weighted Modified Gram-Schmidt (MGS2) orthonormal basis $Q \in \mathbb{R}^{m \times r}$
/// satisfying $Q^\top W Q = I_r$ ($W = \operatorname{diag}(w)$ or $I_m$).
///
/// Built once from input columns and optional diagonal weights, then reused across arbitrarily
/// many target vectors via zero-allocation [`Self::project_residual_in_place`].
///
/// For `m > 128` and `1 < rank < m`, construction reserves one scaled value
/// per row (16 bytes on 64-bit targets). Extreme-range projections on the
/// same large basis serialize access to that buffer. Ordinary projections
/// never lock, and clones have independent scratch buffers.
#[derive(Debug, Clone)]
pub struct WeightedMgsBasis {
    /// Column-major `m x rank` matrix of $W$-orthonormal basis columns ($Q^\top W Q = I_r$).
    basis: Mat<f64>,
    /// Optional non-negative row weights (length `m`).
    weights: Option<Vec<f64>>,
    /// Original input column count `k`.
    input_ncols: usize,
    /// Indices of linearly independent input columns retained in `basis`.
    kept_columns: Vec<usize>,
    /// Select exponent-aware arithmetic when unscaled products are unsafe.
    wide: bool,
    /// Retain the serial dot order for sensitive inactive or low-weight rows.
    serial: bool,
    /// For rank one retain the original ray.
    /// Rounding a unit vector first can change the direction of the projection.
    direction: Option<Vec<f64>>,
    scratch: Option<ScaledScratch>,
}

impl WeightedMgsBasis {
    /// Default relative residual norm cutoff (`1e-9`, corresponding to `norm2 > 1e-18 * orig_norm2`).
    pub const DEFAULT_REL_TOL: f64 = 1e-9;

    /// Build a reusable two-pass weighted MGS basis from matrix `x` ($m \times k$) and
    /// optional non-negative row weights `weights`.
    ///
    /// Zero or collinear columns (residual $W$-norm $\le \text{rel\_tol} \cdot \text{orig\_norm}$)
    /// are skipped gracefully and excluded from [`Self::kept_columns`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `x` is empty, `rel_tol < 0.0`, or any weight is
    /// negative; [`Error::DimensionMismatch`] if `weights.len() != x.nrows()`;
    /// [`Error::NonFiniteInput`] if `x`, `weights`, or `rel_tol` contains non-finite values,
    /// [`Error::AllocationFailed`] on allocation failure or [`Error::NumericalInstability`] for
    /// a nonzero retained basis component outside the representable range.
    pub fn build(x: MatRef<'_, f64>, weights: Option<&[f64]>, rel_tol: f64) -> Result<Self> {
        Self::build_inner(x, weights, rel_tol, false)
    }

    /// Build a reusable two-pass weighted MGS basis from matrix `x` ($m \times k$) and
    /// optional non-negative row weights `weights`, requiring full column rank ($r = k$).
    ///
    /// Uses the same two-pass weighted Modified Gram-Schmidt factorization and exponent-aware
    /// scaling as [`Self::build`], but fails closed on the first zero-norm or numerically
    /// dependent column (residual $W$-norm $\le \text{rel\_tol} \cdot \text{orig\_norm}$,
    /// including columns that vanish on the positive-weight support or when fewer than $k$
    /// strictly positive weights are present).
    ///
    /// When this constructor succeeds, [`Self::rank`] equals `x.ncols()` and
    /// [`Self::kept_columns`] is `0..x.ncols()`.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if `x` is empty, `rel_tol < 0.0`, or any weight is negative,
    /// - [`Error::DimensionMismatch`] if `weights.len() != x.nrows()`,
    /// - [`Error::NonFiniteInput`] if `x`, `weights`, or `rel_tol` contains non-finite values,
    /// - [`Error::SingularMatrix`] if any column has zero weighted norm or residual weighted
    ///   norm $\le \text{rel\_tol} \cdot \text{orig\_norm}$ (including zero-weight degeneracy or
    ///   having fewer than `x.ncols()` positive-weight rows),
    /// - [`Error::AllocationFailed`] on allocation failure, or
    /// - [`Error::NumericalInstability`] if a nonzero retained basis component is outside the
    ///   representable range.
    pub fn build_full_rank(
        x: MatRef<'_, f64>,
        weights: Option<&[f64]>,
        rel_tol: f64,
    ) -> Result<Self> {
        Self::build_inner(x, weights, rel_tol, true)
    }

    fn build_inner(
        x: MatRef<'_, f64>,
        weights: Option<&[f64]>,
        rel_tol: f64,
        require_full_rank: bool,
    ) -> Result<Self> {
        validate_non_empty_mat(x)?;
        // A packed range scan validates all entries, including columns
        // after the numerical rank limit. Fall back to canonical diagnostics
        // on a miss or for strided views that can contain arbitrary padding.
        let check_columns = x
            .try_as_row_major_slice()
            .or_else(|| x.try_as_col_major_slice())
            .is_none_or(extreme);
        if check_columns {
            validate_finite_mat_named("x", x)?;
        }
        validate_tolerance("rel_tol", rel_tol)?;

        let m = x.nrows();
        let k = x.ncols();
        let caller = if require_full_rank {
            "WeightedMgsBasis::build_full_rank"
        } else {
            "WeightedMgsBasis::build"
        };
        // Use the eventual weights allocation for sqrt(w) during construction.
        let mut storage = Vec::new();
        let mut active = m;
        let mut wide = rel_tol <= f64::EPSILON;
        let roots = if let Some(w) = weights {
            if w.len() != m {
                return Err(Error::DimensionMismatch {
                    context: format!("{caller} weights length"),
                    expected: m,
                    actual: w.len(),
                });
            }
            let unusual = with_fma(
                #[inline(always)]
                || {
                    w.iter()
                        .fold(false, |any, &wi| any | (wi < 0.0) | needs_scaling(wi))
                },
            );
            if unusual {
                validate_finite_slice_named("weights", w)?;
                for (idx, &wi) in w.iter().enumerate() {
                    if wi < 0.0 {
                        return Err(Error::InvalidInput {
                            detail: format!(
                                "{caller} requires non-negative weights, got {wi} at index {idx}"
                            ),
                        });
                    }
                }
                wide = true;
            }
            reserve(&mut storage, m)?;
            storage.extend(w.iter().map(|wi| wi.sqrt()));
            active = w.iter().filter(|&&wi| wi > 0.0).count();
            Some(storage.as_slice())
        } else {
            None
        };
        let max_rank = active.min(k);
        let mut first = None;
        let mut cols_q = Vec::new();
        let mut kept_columns = Vec::new();
        // Small panels fit in one allocation. Grow larger factors only as
        // rank increases, so a low-rank input need not allocate a dense copy.
        let initial = max_rank.min((8192 / m).max(1));
        reserve(&mut cols_q, m * initial)?;
        reserve(&mut kept_columns, max_rank)?;
        let ray = |j| -> Result<Vec<f64>> {
            let mut col = Vec::new();
            reserve(&mut col, m)?;
            col.extend((0..m).map(|i| x[(i, j)]));
            Ok(col)
        };

        for j in 0..k {
            if kept_columns.len() == max_rank || rel_tol >= 1.0 {
                if require_full_rank {
                    return Err(rank_deficient_column(j, k, active, rel_tol));
                }
                break;
            }
            let start = cols_q.len();
            cols_q.try_reserve(m).map_err(|_| Error::AllocationFailed {
                bytes: (start + m).saturating_mul(size_of::<f64>()),
                align: align_of::<f64>(),
            })?;
            cols_q.extend((0..m).map(|i| x[(i, j)]));
            let (cols, v) = cols_q.split_at_mut(start);
            if wide || (check_columns && extreme(v)) {
                if first.is_none() && !cols.is_empty() {
                    first = Some(ray(kept_columns[0])?);
                }
                if wide_build(weights, v, cols, first.as_deref(), rel_tol)? {
                    wide = true;
                    kept_columns.push(j);
                } else if require_full_rank {
                    return Err(rank_deficient_column(j, k, active, rel_tol));
                } else {
                    cols_q.truncate(start);
                }
                continue;
            }
            if let Some(leaves_range) = factor_column(weights, roots, cols, v, rel_tol, j)? {
                wide |= leaves_range;
                kept_columns.push(j);
            } else if require_full_rank {
                return Err(rank_deficient_column(j, k, active, rel_tol));
            } else {
                cols_q.truncate(start);
            }
        }

        let rank = kept_columns.len();
        // sqrt(sum(w)) * ||Q[i,:]|| bounds the gain from a unit
        // infinity-norm target to its fitted value on row i. Use a cheap
        // upper estimate and retain the serial order above six bits of gain.
        let serial = !wide
            && rank != 0
            && weights.is_some_and(|w| {
                let gain = rank as f64 * w.iter().sum::<f64>();
                with_fma(
                    #[inline(always)]
                    || {
                        cols_q
                            .iter()
                            .fold(false, |flag, &v| flag | (v * v * gain > 4096.0))
                    },
                )
            });
        let basis = Mat::from_col_major_vec(cols_q, m, rank)?;
        let weights = weights.map(|w| {
            storage.copy_from_slice(w);
            storage
        });

        let direction = if rank == 1 {
            Some(match first {
                Some(v) => v,
                None => ray(kept_columns[0])?,
            })
        } else {
            None
        };
        let scratch = if rank > 1 && rank < m {
            ScaledScratch::for_rows(m)?
        } else {
            None
        };
        Ok(Self {
            scratch,
            wide,
            serial,
            direction,
            basis,
            weights,
            input_ncols: k,
            kept_columns,
        })
    }

    /// Number of rows $m$.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.basis.nrows()
    }

    /// Number of input columns $k$.
    #[inline]
    #[must_use]
    pub const fn input_ncols(&self) -> usize {
        self.input_ncols
    }

    /// Number of linearly independent basis vectors $r \le k$ retained.
    #[inline]
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.basis.ncols()
    }

    /// View of the $m \times r$ $W$-orthonormal basis $Q$ ($Q^\top W Q = I_r$).
    #[inline]
    #[must_use]
    pub fn basis(&self) -> MatRef<'_, f64> {
        self.basis.as_ref()
    }

    /// Original indices of the input columns retained in [`Self::basis`].
    #[inline]
    #[must_use]
    pub fn kept_columns(&self) -> &[usize] {
        &self.kept_columns
    }

    /// Project `y` in place onto the $W$-orthogonal complement of [`Self::basis`]
    /// ($y \leftarrow y - Q (Q^\top W y)$) via two-pass reorthogonalized projection with strictly
    /// `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.nrows()`,
    /// [`Error::NonFiniteInput`] if `y` contains non-finite values, or
    /// [`Error::NumericalInstability`] if the result is not representable or the
    /// exponent workspace is exhausted.
    pub fn project_residual_in_place(&self, y: &mut [f64]) -> Result<()> {
        let m = self.nrows();
        if y.len() != m {
            return Err(Error::DimensionMismatch {
                context: "WeightedMgsBasis::project_residual_in_place y length".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }
        self.project_checked(None, y)
    }

    fn project_checked(&self, src: Option<&[f64]>, y: &mut [f64]) -> Result<()> {
        let m = y.len();
        let r = self.rank();
        let q_flat = self.basis().as_storage_slice();
        let weights = self.weights.as_deref();
        let wide = if self.wide {
            true
        } else if !self.serial
            && let Some(w) = weights
        {
            // Up to eight full four-lane blocks. The generic loop uses
            // exactly the same reductions, including on odd-length tails.
            let done = with_fma(
                #[inline(always)]
                || match y.len() {
                    4 => project_short::<4>(w, q_flat, src, y),
                    8 => project_short::<8>(w, q_flat, src, y),
                    12 => project_short::<12>(w, q_flat, src, y),
                    16 => project_short::<16>(w, q_flat, src, y),
                    20 => project_short::<20>(w, q_flat, src, y),
                    24 => project_short::<24>(w, q_flat, src, y),
                    28 => project_short::<28>(w, q_flat, src, y),
                    32 => project_short::<32>(w, q_flat, src, y),
                    _ => {
                        if outside(src.unwrap_or(y)) {
                            return Ok(false);
                        }
                        if let Some(src) = src {
                            y.copy_from_slice(src);
                        }
                        project_weighted::<false>(w, q_flat, y)?;
                        check_residuals(y)?;
                        Ok(true)
                    }
                },
            )?;
            if done {
                return Ok(());
            }
            true
        } else {
            extreme(src.unwrap_or(y))
        };
        if wide {
            validate_finite_slice_named("y", src.unwrap_or(y))?;
        }
        if let Some(src) = src {
            y.copy_from_slice(src);
        }
        if r == 0 {
            return Ok(());
        }
        if !wide {
            if let Some(w) = weights {
                with_fma(
                    #[inline(always)]
                    || project_weighted::<true>(w, q_flat, y),
                )?;
            } else {
                project_unweighted(q_flat, y)?;
            }
            return check_residuals(y);
        }
        if r == m {
            y.fill(0.0);
            return Ok(());
        }
        wide_project(
            weights,
            self.direction.as_deref().unwrap_or(q_flat),
            y,
            self.scratch.as_ref(),
        )
    }

    /// Copy `y` into `out` and project onto the $W$-orthogonal complement with strictly `0` heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], or
    /// [`Error::NumericalInstability`].
    pub fn project_residual_into(&self, y: &[f64], out: &mut [f64]) -> Result<()> {
        let m = self.nrows();
        if y.len() != m {
            return Err(Error::DimensionMismatch {
                context: "WeightedMgsBasis::project_residual_into y length".to_owned(),
                expected: m,
                actual: y.len(),
            });
        }
        if out.len() != m {
            return Err(Error::DimensionMismatch {
                context: "WeightedMgsBasis::project_residual_into out length".to_owned(),
                expected: m,
                actual: out.len(),
            });
        }
        self.project_checked(Some(y), out)
    }

    /// Project `y` onto the $W$-orthogonal complement of [`Self::basis`], returning a newly
    /// allocated 64-byte aligned residual column [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn project_residual(&self, y: &[f64]) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.nrows())?;
        self.project_residual_into(y, out.as_mut_slice())?;
        Ok(out)
    }
}

/// Convenience one-shot two-pass weighted Modified Gram-Schmidt residual projection
/// $e = (I - Q Q^\top W) y$ of `y` orthogonal to the columns of `x` under optional non-negative
/// row weights `weights`.
///
/// For repeated projections against the same matrix `x` and weights, prefer constructing
/// [`WeightedMgsBasis::build`] once and calling [`WeightedMgsBasis::project_residual_in_place`].
///
/// # Errors
///
/// Propagates validation or numerical errors from [`WeightedMgsBasis::build`] and
/// [`WeightedMgsBasis::project_residual`].
pub fn weighted_mgs_project(
    x: MatRef<'_, f64>,
    weights: Option<&[f64]>,
    y: &[f64],
    rel_tol: f64,
) -> Result<Col<f64>> {
    let basis = WeightedMgsBasis::build(x, weights, rel_tol)?;
    basis.project_residual(y)
}

#[cfg(test)]
mod tests {
    use super::{Error, Mat, WeightedMgsBasis};
    use crate::pow2_f64 as p;

    fn build(x: &[f64], w: &[f64]) -> linearspan_core::Result<WeightedMgsBasis> {
        let a = Mat::from_row_major_slice(x, w.len(), x.len() / w.len())?;
        WeightedMgsBasis::build(a.as_ref(), Some(w), WeightedMgsBasis::DEFAULT_REL_TOL)
    }

    #[test]
    fn weights_and_entries_are_scaled_together() {
        let x = [p(1023), p(-52)];
        let b = build(&x, &[0.0, p(1022)]).unwrap();
        assert_eq!(b.kept_columns(), &[0]);
        assert_eq!(b.basis().as_storage_slice(), &[p(564), p(-511)]);
        let r = b.project_residual(&[0.0, x[1]]).unwrap();
        assert_eq!(r.as_slice(), &[-p(1023), 0.0]);
        let b = build(&x, &[f64::from_bits(1), p(1022)]).unwrap();
        let r = b.project_residual(&[0.0, 1.0]).unwrap();
        assert_eq!(r.as_slice(), &[-p(1021), 1.0]);
        assert_eq!(
            b.project_residual(r.as_slice()).unwrap().as_slice(),
            r.as_slice()
        );
    }

    #[test]
    fn projection_preserves_products_and_cancellation_across_windows() {
        let u = f64::from_bits(1);
        // w[0] * q[0] alone underflows. The three-factor product does not.
        let b = build(&[p(-530), 1.0], &[u, 1.0]).unwrap();
        assert_eq!(
            b.project_residual(&[p(1023), 0.0]).unwrap().as_slice(),
            &[p(1023), -p(-581)]
        );
        // D = 9 * 2^900 + 1. Computing the coefficient first loses 900 bits.
        let b = build(&[3.0, 1.0], &[p(900), 1.0]).unwrap();
        assert_eq!(
            b.project_residual(&[p(600), 0.0]).unwrap().as_slice(),
            &[p(-300) / 9.0, -p(600) / 3.0]
        );
        for order in [[0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3]] {
            let w = order.map(|i| [p(900), p(900), 1.0, 0.0][i]);
            let y = order.map(|i| [p(1000), -p(1000), 1.0, 0.0][i]);
            let b = build(&[1.0; 4], &w).unwrap();
            let mut out = [0.0; 4];
            b.project_residual_into(&y, &mut out).unwrap();
            assert_eq!(out, [y[0], y[1], y[2], -p(-901)]);
        }
    }

    #[test]
    fn reorthogonalization_does_not_double_an_inactive_row_correction() {
        let s = p(200);
        let b = build(&[1.0, s, 1.0, -s, 1.0, 1.0, 1.0, 0.0], &[s, s, 1.0, 0.0]).unwrap();
        // The weighted mean of x_1 rounds to 2^-201. Subtracting it
        // cannot change any active entry in binary64.
        let exact = -p(-501) / 2.0_f64.sqrt();
        assert!((b.basis()[(3, 1)] / exact - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn true_underflow_or_overflow_is_not_an_empty_fit() {
        let u = f64::from_bits(1);
        for x in [[1e308, 1e-250], [u, 4.0]] {
            assert!(matches!(
                build(&x, &[0.0, 1.0]),
                Err(Error::NumericalInstability { .. })
            ));
        }
        let b = build(&[1.0, 1.0], &[u, u]).unwrap();
        assert_eq!(b.project_residual(&[u, -u]).unwrap().as_slice(), &[u, -u]);
        assert_eq!(b.project_residual(&[u, u]).unwrap().as_slice(), &[0.0, 0.0]);
        assert!(matches!(
            b.project_residual(&[u, 0.0]),
            Err(Error::NumericalInstability { .. })
        ));
        let b = build(&[2.0, 1.0], &[0.0, 1.0]).unwrap();
        assert!(matches!(
            b.project_residual(&[0.0, f64::MAX]),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn large_projection_keeps_out_of_range_intermediates() {
        // The first direction subtracts 2 * MAX on row 2. The next
        // direction cancels that correction exactly.
        let mut x = [0.0; 2 * 129];
        x[..6].copy_from_slice(&[1.0, 1.0, 1.0, -1.0, 4.0, 4.0]);
        let mut w = [0.0; 129];
        w[..2].fill(1.0);
        let basis = build(&x, &w).unwrap();
        for b in [&basis, &basis.clone(), &basis] {
            let mut y = [0.0; 129];
            y[1] = f64::MAX;
            b.project_residual_in_place(&mut y).unwrap();
            assert_eq!(y, [0.0; 129]);
            y[0] = f64::from_bits(1);
            b.project_residual_in_place(&mut y).unwrap();
            assert_eq!(y[2], -4.0 * f64::from_bits(1));
        }
    }

    #[test]
    fn spanning_the_support_interpolates_positive_rows() {
        let u = f64::from_bits(1);
        let b = build(&[3.0, 5.0, 4.0, 3.0, 0.0, 0.0], &[2.0, 7.0, 0.0]).unwrap();
        let r = b.project_residual(&[u, 2.0 * u, 7.0]).unwrap();
        assert_eq!(r.as_slice(), &[0.0, 0.0, 7.0]);
    }

    #[test]
    fn empty_support_and_numerical_rank_ignore_zero_weight_rows() {
        let x = [p(1023), 0.0, 0.0, 1.0, 0.0, p(-600)];
        let b = build(&x, &[0.0; 3]).unwrap();
        assert_eq!(b.rank(), 0);
        assert_eq!(
            b.project_residual(&[1.0, -1.0, 0.0]).unwrap().as_slice(),
            &[1.0, -1.0, 0.0]
        );
        let b = build(&x, &[0.0, p(900), 1.0]).unwrap();
        assert_eq!(b.kept_columns(), &[1]);
        let a = Mat::from_row_major_slice(&[1.0, 1.0, 0.0, p(-40), 0.0, 0.0], 3, 2).unwrap();
        for exp in [-900, 0, 900] {
            for (tol, rank) in [(p(-39), 1), (p(-41), 2)] {
                let b = WeightedMgsBasis::build(a.as_ref(), Some(&[p(exp); 3]), tol).unwrap();
                assert_eq!(b.rank(), rank);
            }
        }
    }

    #[test]
    fn ordinary_weighted_panels_cover_vector_tails_and_strided_padding() {
        for m in [7, 8, 11, 12, 15, 16, 17, 20, 24, 28, 31, 32, 33, 129, 513] {
            // The NaNs in physical padding are not matrix entries.
            let mut data = vec![f64::NAN; 6 * m];
            let mut w = vec![0.0; m];
            let mut y = vec![0.0; m];
            for i in 0..m {
                let u = i as f64 / m as f64;
                data[i * 6..i * 6 + 4].copy_from_slice(&[1.0, u, 2.0 * u, u * u]);
                w[i] = (i % 5) as f64 / 4.0;
                y[i] = ((i * 17 + 3) % 23) as f64 / 13.0 - 1.0;
            }
            let a = super::MatRef::from_strided_slice(&data, m, 4, 6, 1).unwrap();
            let basis = WeightedMgsBasis::build(a, Some(&w), 1e-10).unwrap();
            assert_eq!(basis.kept_columns(), &[0, 1, 3]);
            let mut out = vec![42.0; m + 2];
            basis.project_residual_into(&y, &mut out[1..m + 1]).unwrap();
            assert_eq!((out[0], out[m + 1]), (42.0, 42.0));
            let mut projected = y.clone();
            basis.project_residual_in_place(&mut projected).unwrap();
            assert_eq!(projected, &out[1..m + 1]);
            // Independent serial reconstruction, including the inactive rows.
            let mut fit = vec![0.0; m];
            for q in basis.basis().as_storage_slice().chunks_exact(m) {
                let dot = |x: &[f64]| (0..m).map(|i| w[i] * q[i] * x[i]).sum::<f64>();
                let coefficient = dot(&y);
                assert!(dot(&projected).abs() < 1e-12);
                for i in 0..m {
                    fit[i] += coefficient * q[i];
                }
            }
            for i in 0..m {
                assert!((projected[i] + fit[i] - y[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn large_inactive_row_retains_serial_fma_order() {
        let w = [0.0, 1.0, 0.25, 1.0, 0.75, 0.5, 0.25, 1.0];
        let b = build(&[p(36), 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &w).unwrap();
        let y = [2.0, 0.2, -4.0, 0.1, 0.5, 0.25, -0.5, 1.0];
        let mut expected = y;
        let q = b.basis().as_storage_slice();
        for _ in 0..2 {
            let mut s = 0.0;
            for i in 0..8 {
                s = (w[i] * q[i]).mul_add(expected[i], s);
            }
            for i in 0..8 {
                expected[i] = (-s).mul_add(q[i], expected[i]);
            }
        }
        let mut got = y;
        b.project_residual_in_place(&mut got).unwrap();
        assert_eq!(got.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn range_screen_preserves_diagnostics_and_output_on_invalid_input() {
        let a = Mat::from_row_major_slice(&[1.0, f64::NAN, f64::INFINITY, 1.0], 2, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build(a.as_ref(), None, 1e-9),
            Err(Error::NonFiniteInput { name, index:1 }) if name == "x"
        ));
        assert!(matches!(
            build(&[1.0; 4], &[1.0, -1.0, f64::NAN, 0.0]),
            Err(Error::NonFiniteInput { name, index:2 }) if name == "weights"
        ));
        assert!(matches!(
            build(&[1.0; 4], &[1.0, -1.0, 0.0, 0.0]),
            Err(Error::InvalidInput { .. })
        ));
        for w in [[0.0; 4], [1.0; 4]] {
            let b = build(&[1.0; 4], &w).unwrap();
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut out = [42.0; 4];
                assert!(matches!(
                    b.project_residual_into(&[0.0, bad, 2.0, f64::NAN], &mut out),
                    Err(Error::NonFiniteInput { name, index:1 }) if name == "y"
                ));
                assert_eq!(out, [42.0; 4]);
            }
        }
    }

    #[test]
    fn build_full_rank_matches_build_on_ordinary_and_wide_scales() {
        // Ordinary scale: both unweighted and weighted (including an inactive zero-weight row).
        let x = Mat::from_row_major_slice(
            &[
                1.0, 0.0, 1.0, // row 0
                1.0, 1.0, 0.0, // row 1
                1.0, 2.0, 4.0, // row 2
                1.0, 3.0, 9.0, // row 3
                1.0, 4.0, 16.0, // row 4 (zero weight in weighted case)
            ],
            5,
            3,
        )
        .unwrap();
        let y = [2.5, -1.0, 3.25, 0.75, -4.0];
        let w = [1.0, 0.5, 2.0, 1.5, 0.0];

        for weights in [None, Some(w.as_slice())] {
            let expected =
                WeightedMgsBasis::build(x.as_ref(), weights, WeightedMgsBasis::DEFAULT_REL_TOL)
                    .unwrap();
            let got = WeightedMgsBasis::build_full_rank(
                x.as_ref(),
                weights,
                WeightedMgsBasis::DEFAULT_REL_TOL,
            )
            .unwrap();
            assert_eq!(got.rank(), 3);
            assert_eq!(got.kept_columns(), &[0, 1, 2]);
            assert_eq!(
                got.basis()
                    .as_storage_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .basis()
                    .as_storage_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                got.project_residual(&y)
                    .unwrap()
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .project_residual(&y)
                    .unwrap()
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        // Wide scales (both extreme exponents in weights and extreme entries in x).
        let x_wide = Mat::from_row_major_slice(
            &[p(200), 1.0, 1.0, p(-200), -1.0, 0.5, p(100), -p(100), 2.0],
            3,
            3,
        )
        .unwrap();
        for exp in [-900, 900] {
            let w_wide = [p(exp), p(exp), p(exp)];
            let expected = WeightedMgsBasis::build(
                x_wide.as_ref(),
                Some(&w_wide),
                WeightedMgsBasis::DEFAULT_REL_TOL,
            )
            .unwrap();
            let got = WeightedMgsBasis::build_full_rank(
                x_wide.as_ref(),
                Some(&w_wide),
                WeightedMgsBasis::DEFAULT_REL_TOL,
            )
            .unwrap();
            assert_eq!(got.rank(), 3);
            assert_eq!(got.kept_columns(), &[0, 1, 2]);
            assert_eq!(
                got.basis()
                    .as_storage_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .basis()
                    .as_storage_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn build_full_rank_rejects_dependent_zero_and_weight_degenerate_columns() {
        let tol = WeightedMgsBasis::DEFAULT_REL_TOL;

        // Duplicate column (col 1 == col 0) and linear combination (col 2 == 2*col0 - 3*col1).
        let x_dup = Mat::from_row_major_slice(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0], 3, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_dup.as_ref(), None, tol),
            Err(Error::SingularMatrix { .. })
        ));
        let x_comb = Mat::from_row_major_slice(
            &[
                1.0, 0.0, 2.0, // row 0
                0.0, 1.0, -3.0, // row 1
                1.0, 1.0, -1.0, // row 2
                2.0, -1.0, 7.0, // row 3
            ],
            4,
            3,
        )
        .unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_comb.as_ref(), Some(&[1.0, 2.0, 0.5, 1.5]), tol),
            Err(Error::SingularMatrix { .. })
        ));

        // Zero column (both first column and trailing column).
        let x_zero0 = Mat::from_row_major_slice(&[0.0, 1.0, 0.0, 2.0, 0.0, 3.0], 3, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_zero0.as_ref(), None, tol),
            Err(Error::SingularMatrix { .. })
        ));
        let x_zero1 = Mat::from_row_major_slice(&[1.0, 0.0, 2.0, 0.0, 3.0, 0.0], 3, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_zero1.as_ref(), None, tol),
            Err(Error::SingularMatrix { .. })
        ));

        // Zero-weight-degenerate columns across ordinary and wide scales.
        let x_ord = Mat::from_row_major_slice(&[5.0, 0.0, 0.0, 1.0, 0.0, 2.0], 3, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_ord.as_ref(), Some(&[0.0, 1.0, 1.0]), tol),
            Err(Error::SingularMatrix { .. })
        ));
        let x_wide_deg =
            Mat::from_row_major_slice(&[p(1023), 0.0, 0.0, 1.0, 0.0, p(-600)], 3, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_wide_deg.as_ref(), Some(&[0.0; 3]), tol),
            Err(Error::SingularMatrix { .. })
        ));
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_wide_deg.as_ref(), Some(&[0.0, p(900), 1.0]), tol),
            Err(Error::SingularMatrix { .. })
        ));

        // Fewer positive-weight rows than columns (active < k), including with rel_tol = 0.0.
        let x_3cols = Mat::from_row_major_slice(
            &[
                1.0, 0.0, 1.0, // row 0
                0.0, 1.0, 1.0, // row 1
                0.0, 0.0, 1.0, // row 2 (zero weight)
                0.0, 0.0, 2.0, // row 3 (zero weight)
            ],
            4,
            3,
        )
        .unwrap();
        for t in [0.0, tol] {
            assert!(matches!(
                WeightedMgsBasis::build_full_rank(x_3cols.as_ref(), Some(&[1.0, 1.0, 0.0, 0.0]), t),
                Err(Error::SingularMatrix { .. })
            ));
        }

        // Wide matrix m < k and rel_tol >= 1.0.
        let x_short = Mat::from_row_major_slice(&[1.0, 0.0, 1.0, 0.0, 1.0, 1.0], 2, 3).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_short.as_ref(), None, tol),
            Err(Error::SingularMatrix { .. })
        ));
        let x_eye = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_eye.as_ref(), None, 1.0),
            Err(Error::SingularMatrix { .. })
        ));

        // Near-collinear threshold parity across ordinary and wide weight exponents.
        let a = Mat::from_row_major_slice(&[1.0, 1.0, 0.0, p(-40), 0.0, 0.0], 3, 2).unwrap();
        for exp in [-900, 0, 900] {
            assert!(matches!(
                WeightedMgsBasis::build_full_rank(a.as_ref(), Some(&[p(exp); 3]), p(-39)),
                Err(Error::SingularMatrix { .. })
            ));
            let ok =
                WeightedMgsBasis::build_full_rank(a.as_ref(), Some(&[p(exp); 3]), p(-41)).unwrap();
            assert_eq!(ok.rank(), 2);
            assert_eq!(ok.kept_columns(), &[0, 1]);
        }
    }

    #[test]
    fn build_full_rank_fails_closed_on_invalid_inputs() {
        let tol = WeightedMgsBasis::DEFAULT_REL_TOL;

        // Empty matrices.
        let empty_rows = super::MatRef::from_row_major_slice(&[], 0, 2).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(empty_rows, None, tol),
            Err(Error::InvalidInput { .. })
        ));
        let empty_cols = super::MatRef::from_row_major_slice(&[], 2, 0).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(empty_cols, None, tol),
            Err(Error::InvalidInput { .. })
        ));

        let x = Mat::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();

        // Invalid tolerances.
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x.as_ref(), None, -1e-9),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x.as_ref(), None, f64::NAN),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x.as_ref(), None, f64::INFINITY),
            Err(Error::NonFiniteInput { .. })
        ));

        // Weight length mismatch, negative weights, and non-finite weights.
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x.as_ref(), Some(&[1.0]), tol),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x.as_ref(), Some(&[1.0, -0.5]), tol),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x.as_ref(), Some(&[1.0, f64::NAN]), tol),
            Err(Error::NonFiniteInput { name, index: 1 }) if name == "weights"
        ));

        // Non-finite x fails with NonFiniteInput even when earlier columns are collinear.
        let x_nan = Mat::from_row_major_slice(&[1.0, 1.0, f64::NAN, 2.0, 2.0, 1.0], 2, 3).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_nan.as_ref(), None, tol),
            Err(Error::NonFiniteInput { name, .. }) if name == "x"
        ));

        // Genuine normalization overflow stays NumericalInstability (not SingularMatrix).
        let x_ovf = Mat::from_row_major_slice(&[1e308, 1e-250], 2, 1).unwrap();
        assert!(matches!(
            WeightedMgsBasis::build_full_rank(x_ovf.as_ref(), Some(&[0.0, 1.0]), tol),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
