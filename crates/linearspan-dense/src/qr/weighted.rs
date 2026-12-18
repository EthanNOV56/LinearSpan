//! Reusable weighted projections for `alfars-expr` cross-sectional neutralization
//! (`FwlRowBasis` and `cs_neutralize_f64`, dense specification §1.3).

use std::sync::Mutex;

use crate::qr_small::validate_tolerance;
use crate::reuse::{reserve, resize};
use crate::{ilog2_floor_pos, scale_by_pow2_exp};
use linearspan_blas::{axpy, dot};
use linearspan_core::{
    Col, Error, ExactAccumulator, Mat, MatRef, Result, exact_pow2_scale, l2_norm, two_prod,
    validate_finite_mat_named, validate_finite_slice_named, validate_non_empty_mat,
};

// The ordinary path only sees finite nonzero entries in [2^-128, 2^49).
// Even a 64-bit slice of triple products has headroom in that range.
#[inline]
fn extreme(x: &[f64]) -> bool {
    x.iter().fold(false, |any, &v| {
        let ordinary = (v.abs() >= crate::pow2_f64(-128)) & (v.abs() < crate::pow2_f64(49));
        any | ((v != 0.0) & !ordinary)
    })
}

// In the exceptional path a nonzero value is mantissa * 2^exp, 1 <= |mantissa| < 2.
// In particular neither weighted norms nor projection coefficients have to fit in f64.
#[derive(Clone, Copy, Debug, Default)]
struct Scaled {
    mant: f64,
    exp: i32,
}

impl Scaled {
    const ZERO: Self = Self { mant: 0.0, exp: 0 };

    fn new(value: f64, exp: i32) -> Self {
        if value == 0.0 {
            return Self::ZERO;
        }
        let shift = ilog2_floor_pos(value);
        Self {
            mant: scale_by_pow2_exp(value, -shift),
            exp: exp + shift,
        }
    }

    fn checked(self) -> Result<f64> {
        let value = scale_by_pow2_exp(self.mant, self.exp);
        if !value.is_finite() || (value == 0.0 && self.mant != 0.0) {
            return Err(Error::NumericalInstability {
                detail: "weighted MGS component is outside the representable range".to_owned(),
            });
        }
        Ok(value)
    }

    fn sqrt(self) -> Self {
        let odd = self.exp.rem_euclid(2);
        Self::new(
            scale_by_pow2_exp(self.mant, odd).sqrt(),
            self.exp.div_euclid(2),
        )
    }

    fn div(self, b: Self) -> Self {
        Self::new(self.mant / b.mant, self.exp - b.exp)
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

impl From<f64> for Scaled {
    fn from(x: f64) -> Self {
        Self::new(x, 0)
    }
}

// Each exact three-factor term has at most 159 significant bits. A window
// with top exponent 832 and width 1408 leaves the least bit at -732 or above,
// and even a 64-bit slice sum below 2^900. After cancellation an omitted
// tail can matter only if |sum| < 2^-448 (all omitted terms sum to < 2^-509).
// In that case move the exact remainder into the next window, including
// every bit lost by rounding the partial sum.
fn sum_products(
    terms: impl Iterator<Item = [Scaled; 3]> + Clone,
    mut expansion: Option<&mut Expansion>,
) -> Scaled {
    let terms = terms.filter_map(|[w, x, y]| {
        if w.mant == 0.0 || x.mant == 0.0 || y.mant == 0.0 {
            None
        } else {
            Some((w.exp + x.exp + y.exp, w.mant, x.mant, y.mant))
        }
    });
    let Some(mut top) = terms.clone().map(|p| p.0).max() else {
        return Scaled::ZERO;
    };
    let mut sum = ExactAccumulator::new();
    let mut estimate = None;
    loop {
        let mut omitted = false;
        for (e, w, x, y) in terms.clone() {
            if e > top {
                continue;
            }
            if e <= top - 1408 {
                omitted = true;
                continue;
            }
            let (xy, xy_err) = two_prod(x, y);
            let w_scaled = scale_by_pow2_exp(w, e - top + 832);
            for part in [xy, xy_err] {
                let (hi, lo) = two_prod(part, w_scaled);
                sum.add(hi);
                sum.add(lo);
            }
        }
        let mut total = sum.finalize();
        if !omitted || total.abs() >= crate::pow2_f64(-448) {
            let answer = *estimate.get_or_insert_with(|| Scaled::new(total, top - 832));
            let Some(out) = expansion.as_deref_mut() else {
                return answer;
            };
            while total != 0.0 {
                if let Some(next) = out.parts.get_mut(out.len) {
                    *next = Scaled::new(total, top - 832);
                }
                out.len += 1;
                sum.add(-total);
                total = sum.finalize();
            }
            if !omitted {
                return answer;
            }
            top -= 1408;
            continue;
        }
        let mut carry = ExactAccumulator::new();
        while total != 0.0 {
            carry.add(scale_by_pow2_exp(total, 1408));
            sum.add(-total);
            total = sum.finalize();
        }
        sum = carry;
        top -= 1408;
    }
}

fn wide_dot<T: Into<Scaled> + Copy, U: Into<Scaled> + Copy>(
    weights: Option<&[f64]>,
    x: &[T],
    y: &[U],
    expansion: Option<&mut Expansion>,
) -> Scaled {
    sum_products(
        x.iter()
            .zip(y)
            .enumerate()
            .map(|(i, (&xi, &yi))| [weights.map_or(1.0, |w| w[i]).into(), xi.into(), yi.into()]),
        expansion,
    )
}

// Retain the exact dot products as sums of binary64 terms. Four rounded
// operands can cancel by thousands of bits even with an exactly rounded
// coefficient. Each 1408-bit window yields at most 32 nonoverlapping terms,
// so 160 terms cover the entire 6292-bit span of three binary64 operands.
struct Expansion {
    parts: [Scaled; 160],
    len: usize,
}

impl Expansion {
    fn dot<T: Into<Scaled> + Copy>(
        w: Option<&[f64]>,
        q: &[f64],
        x: &[T],
    ) -> Result<(Self, Scaled)> {
        let mut exact = Self {
            parts: [Scaled::ZERO; 160],
            len: 0,
        };
        let result = wide_dot(w, q, x, Some(&mut exact));
        if exact.len > exact.parts.len() {
            return Err(Error::NumericalInstability {
                detail: "weighted MGS exhausted exponent range during reorthogonalization"
                    .to_owned(),
            });
        }
        Ok((exact, result))
    }

    fn times(&self, x: Scaled) -> impl Iterator<Item = [Scaled; 3]> + Clone {
        self.parts[..self.len]
            .iter()
            .map(move |&p| [p, x, 1.0.into()])
    }
}

fn wide_build(
    w: Option<&[f64]>,
    x: &[f64],
    cols: &[Vec<f64>],
    first: Option<&[f64]>,
    tol: f64,
) -> Result<Option<Vec<f64>>> {
    let original = wide_dot(w, x, x, None).sqrt();
    if original.mant == 0.0 {
        return Ok(None);
    }
    let mut v = Vec::new();
    reserve(&mut v, x.len())?;
    v.extend(x.iter().copied().map(Scaled::from));
    // The exact rank-one numerator already applies the idempotent projector.
    // Reapplying it to rounded coordinates can double an inactive-row update.
    let passes = if cols.len() == 1 { 1 } else { 2 };
    for _ in 0..passes {
        for (j, q) in cols.iter().enumerate() {
            let ray = if j == 0 { first.unwrap_or(q) } else { q };
            project_one(w, ray, &mut v, Ok)?;
        }
    }
    let norm = if cols.is_empty() {
        original
    } else {
        wide_dot(w, &v, &v, None).sqrt()
    };
    if norm.below_cutoff(tol, original) {
        return Ok(None);
    }
    let mut q = Vec::new();
    reserve(&mut q, x.len())?;
    for vi in v {
        q.push(vi.div(norm).checked()?);
    }
    Ok(Some(q))
}

const LOCAL: usize = 128;

// Scratch contents belong to the previous caller. Never print or clone them.
struct ProjectionScratch {
    rows: usize,
    values: Mutex<Vec<Scaled>>,
}

impl ProjectionScratch {
    fn new(rows: usize) -> Result<Self> {
        let mut values = Vec::new();
        resize(&mut values, rows, Scaled::ZERO)?;
        Ok(Self {
            rows,
            values: Mutex::new(values),
        })
    }
}

impl Clone for ProjectionScratch {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            values: Mutex::new(vec![Scaled::ZERO; self.rows]),
        }
    }
}

impl std::fmt::Debug for ProjectionScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProjectionScratch")
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

fn wide_project(
    w: Option<&[f64]>,
    q: &[f64],
    y: &mut [f64],
    scratch: Option<&ProjectionScratch>,
) -> Result<()> {
    // For rank one, (I - P)^2 = I - P exactly. Reprojecting a rounded
    // intermediate would double some corrections on inactive observations.
    if q.len() == y.len() {
        return project_one(w, q, y, Scaled::checked);
    }
    let m = y.len();
    let mut local = [Scaled::ZERO; LOCAL];
    let mut guard;
    let v = if let Some(scratch) = scratch {
        guard = scratch
            .values
            .lock()
            .map_err(|_| Error::NumericalInstability {
                detail: "weighted MGS projection scratch lock poisoned".to_owned(),
            })?;
        guard.as_mut_slice()
    } else {
        &mut local[..m]
    };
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
    let (n, numerator) = Expansion::dot(weights, q, y)?;
    if numerator.mant == 0.0 {
        return Ok(());
    }
    let (d, denominator) = Expansion::dot(weights, q, q)?;
    for (yi, &qi) in y.iter_mut().zip(q) {
        if qi != 0.0 {
            let residual = sum_products(d.times((*yi).into()).chain(n.times((-qi).into())), None);
            *yi = store(residual.div(denominator))?;
        }
    }
    Ok(())
}

/// Ordinary-range weighted inner product $\sum_i w_i x_i y_i$.
#[inline]
fn weighted_dot(weights: Option<&[f64]>, x: &[f64], y: &[f64]) -> Result<f64> {
    match weights {
        None => dot(x, y),
        Some(w) => {
            let mut sum = 0.0_f64;
            for ((&wi, &xi), &yi) in w.iter().zip(x.iter()).zip(y.iter()) {
                sum = (wi * xi).mul_add(yi, sum);
            }
            Ok(sum)
        }
    }
}

/// Ordinary-range weighted Euclidean norm $\sqrt{\sum_i w_i x_i^2}$ for $w_i \ge 0$.
fn weighted_l2_norm(weights: Option<&[f64]>, x: &[f64]) -> f64 {
    match weights {
        None => l2_norm(x),
        Some(w) => {
            let mut max_term = 0.0_f64;
            for (&wi, &xi) in w.iter().zip(x.iter()) {
                if wi > 0.0 && xi != 0.0 {
                    let t = wi.sqrt() * xi.abs();
                    if !t.is_finite() {
                        return f64::INFINITY;
                    }
                    if t > max_term {
                        max_term = t;
                    }
                }
            }
            if max_term == 0.0 {
                return 0.0;
            }
            let scale = exact_pow2_scale(max_term);
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for (&wi, &xi) in w.iter().zip(x.iter()) {
                if wi > 0.0 && xi != 0.0 {
                    let s = (wi.sqrt() * xi) / scale;
                    let sq = s * s;
                    let t = sum + sq;
                    if sum >= sq {
                        comp += (sum - t) + sq;
                    } else {
                        comp += (sq - t) + sum;
                    }
                    sum = t;
                }
            }
            (sum + comp).sqrt() * scale
        }
    }
}

/// Reusable two-pass weighted Modified Gram-Schmidt (MGS2) orthonormal basis $Q \in \mathbb{R}^{m \times r}$
/// satisfying $Q^\top W Q = I_r$ ($W = \operatorname{diag}(w)$ or $I_m$).
///
/// Built once from covariate columns and weights, then reused across arbitrarily many target
/// vectors via zero-allocation [`Self::project_residual_in_place`] (e.g., cross-sectional FWL
/// factor neutralization in `alfars-expr`).
///
/// For `m > 128` and `1 < rank < m`, construction reserves one scaled value
/// per row (16 bytes on 64-bit targets). Extreme-range projections on the
/// same large basis serialize access to that buffer. Ordinary projections
/// never lock, and clones have independent scratch buffers.
#[derive(Debug, Clone)]
pub struct WeightedMgsBasis {
    /// Column-major `m x rank` matrix of $W$-orthonormal basis columns ($Q^\top W Q = I_r$).
    basis: Mat<f64>,
    /// Optional non-negative observation weights (length `m`).
    weights: Option<Vec<f64>>,
    /// Original covariate column count `k`.
    input_ncols: usize,
    /// Indices of linearly independent input columns retained in `basis`.
    kept_columns: Vec<usize>,
    /// Select exponent-aware arithmetic when unscaled products are unsafe.
    wide: bool,
    /// For rank one retain the original ray in the column scratch buffer.
    /// Rounding a unit vector first can change the direction of the projection.
    direction: Option<Vec<f64>>,
    scratch: Option<ProjectionScratch>,
}

impl WeightedMgsBasis {
    /// Default relative residual norm cutoff (`1e-9`, corresponding to `norm2 > 1e-18 * orig_norm2`).
    pub const DEFAULT_REL_TOL: f64 = 1e-9;

    /// Build a reusable two-pass weighted MGS basis from covariate matrix `x` ($m \times k$) and
    /// optional non-negative observation weights `weights`.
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
        validate_non_empty_mat(x)?;
        validate_finite_mat_named("x", x)?;
        validate_tolerance("rel_tol", rel_tol)?;

        let m = x.nrows();
        let k = x.ncols();
        if let Some(w) = weights {
            if w.len() != m {
                return Err(Error::DimensionMismatch {
                    context: "WeightedMgsBasis::build weights length".to_owned(),
                    expected: m,
                    actual: w.len(),
                });
            }
            validate_finite_slice_named("weights", w)?;
            for (idx, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "WeightedMgsBasis::build requires non-negative weights, got {wi} at index {idx}"
                        ),
                    });
                }
            }
        }

        let active = weights.map_or(m, |w| w.iter().filter(|&&wi| wi > 0.0).count());
        let max_rank = active.min(k);
        let mut wide = weights.is_some_and(extreme) || rel_tol <= f64::EPSILON;
        let mut first = None;
        let mut cols_q = Vec::new();
        let mut kept_columns = Vec::new();
        let mut v = Vec::new();
        reserve(&mut cols_q, max_rank)?;
        reserve(&mut kept_columns, max_rank)?;
        resize(&mut v, m, 0.0)?;

        for j in 0..k {
            if cols_q.len() == max_rank || rel_tol >= 1.0 {
                break;
            }
            for (i, dst) in v.iter_mut().enumerate() {
                *dst = x[(i, j)];
            }
            if wide || extreme(&v) {
                if first.is_none() && !cols_q.is_empty() {
                    let mut ray = Vec::new();
                    reserve(&mut ray, m)?;
                    ray.extend((0..m).map(|i| x[(i, kept_columns[0])]));
                    first = Some(ray);
                }
                if let Some(q) = wide_build(weights, &v, &cols_q, first.as_deref(), rel_tol)? {
                    wide = true;
                    cols_q.push(q);
                    kept_columns.push(j);
                }
                continue;
            }
            let orig_norm = weighted_l2_norm(weights, &v);
            if !orig_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("WeightedMgsBasis::build column {j} norm became non-finite"),
                });
            }
            if orig_norm == 0.0 {
                continue;
            }

            // Two-pass weighted Modified Gram-Schmidt for machine-precision W-orthogonality.
            for _pass in 0..2 {
                for q_l in &cols_q {
                    let alpha = weighted_dot(weights, q_l, &v)?;
                    if !alpha.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "WeightedMgsBasis::build projection coefficient became non-finite on column {j}"
                            ),
                        });
                    }
                    if alpha != 0.0 {
                        axpy(-alpha, q_l, &mut v)?;
                    }
                }
            }

            let res_norm = if cols_q.is_empty() {
                orig_norm
            } else {
                weighted_l2_norm(weights, &v)
            };
            if !res_norm.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "WeightedMgsBasis::build residual norm became non-finite on column {j}"
                    ),
                });
            }
            if res_norm == 0.0 || res_norm <= rel_tol * orig_norm {
                continue;
            }

            let mut q_new = Vec::new();
            reserve(&mut q_new, m)?;
            for &vi in &v {
                let scaled = vi / res_norm;
                if !scaled.is_finite() || (scaled == 0.0 && vi != 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "WeightedMgsBasis::build normalization became non-finite on column {j}"
                        ),
                    });
                }
                q_new.push(scaled);
            }
            wide |= extreme(&q_new);
            cols_q.push(q_new);
            kept_columns.push(j);
        }

        let rank = cols_q.len();
        let mut basis = Mat::<f64>::try_zeros(m, rank)?;
        let flat = basis
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal WeightedMgsBasis is not column-major".to_owned(),
            })?;
        for (dest, col) in flat.chunks_exact_mut(m).zip(cols_q) {
            dest.copy_from_slice(&col);
        }
        let weights = if let Some(w) = weights {
            let mut copy = Vec::new();
            reserve(&mut copy, m)?;
            copy.extend_from_slice(w);
            Some(copy)
        } else {
            None
        };

        let direction = (rank == 1).then(|| {
            if k != 1 {
                for (i, dst) in v.iter_mut().enumerate() {
                    *dst = x[(i, kept_columns[0])];
                }
            }
            v
        });
        let scratch = if m > LOCAL && rank > 1 && rank < m {
            Some(ProjectionScratch::new(m)?)
        } else {
            None
        };
        Ok(Self {
            scratch,
            wide,
            direction,
            basis,
            weights,
            input_ncols: k,
            kept_columns,
        })
    }

    /// Number of observations $m$.
    #[inline]
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.basis.nrows()
    }

    /// Number of input covariate columns $k$.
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

    /// Original indices of the covariate columns retained in [`Self::basis`].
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
        // The range test includes the exponent shared by infinities and NaNs.
        let wide = self.wide || extreme(y);
        if wide {
            validate_finite_slice_named("y", y)?;
        }
        let r = self.rank();
        if r == 0 {
            return Ok(());
        }

        let q_flat = self
            .basis
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal WeightedMgsBasis is not column-major".to_owned(),
            })?;
        let w = self.weights.as_deref();
        if wide {
            if r == m {
                y.fill(0.0);
                return Ok(());
            }
            return wide_project(
                w,
                self.direction.as_deref().unwrap_or(q_flat),
                y,
                self.scratch.as_ref(),
            );
        }

        for _pass in 0..2 {
            for l in 0..r {
                let q_l = &q_flat[l * m..(l + 1) * m];
                let alpha = weighted_dot(w, q_l, y)?;
                if !alpha.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "WeightedMgsBasis projection coefficient became non-finite"
                            .to_owned(),
                    });
                }
                if alpha != 0.0 {
                    axpy(-alpha, q_l, y)?;
                }
            }
        }
        if !y.iter().fold(true, |ok, v| ok & v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "WeightedMgsBasis projection produced non-finite residuals".to_owned(),
            });
        }
        Ok(())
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
        validate_finite_slice_named("y", y)?;
        out.copy_from_slice(y);
        self.project_residual_in_place(out)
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
/// observation weights `weights`.
///
/// For repeated projections against the same design matrix `x` and weights, prefer constructing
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
}
