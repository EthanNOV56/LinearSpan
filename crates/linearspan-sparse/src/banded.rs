//! Symmetric positive definite (SPD) banded Cholesky factorization, linear solver,
//! and Takahashi (1973) exact `O(n b^2)` banded inverse trace `tr(A^{-1} B)`.

use linearspan_blas::blas1::with_fma;
use linearspan_core::minor::{CertifiedColumn, MAX_ORDER, PROBE_LIMIT, PivotProbe};
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, Result, Workspace, two_sum};

use crate::equilibration::{SymmetricScale, checked_scale, checked_solution, needs_scaling};

use crate::{filled_vec, neumaier_add, validate_finite_slice};

// A zero result can be exact cancellation, but a nonzero product that
// vanishes on an initially empty slot is always a range failure.
#[inline]
fn band_update(a: f64, b: f64, c: f64) -> Result<f64> {
    let value = a.mul_add(b, c);
    if value == 0.0 && c == 0.0 && a != 0.0 && b != 0.0 {
        return Err(Error::NumericalInstability {
            detail: "banded update underflowed".to_owned(),
        });
    }
    Ok(value)
}

/// Validate lower-band slice shapes and finiteness for a symmetric `n x n` banded matrix.
///
/// Accepts both compact subdiagonals (`lower_bands[k].len() == n - k`) and LAPACK/SciPy
/// padded subdiagonals (`lower_bands[k].len() == n`), where the active entries for
/// subdiagonal `k` are `lower_bands[k][0..(n - k)]` storing `A[j + k, j]`.
fn validate_lower_bands(
    lower_bands: &[&[f64]],
    expected_n: Option<usize>,
    label: &str,
) -> Result<(usize, usize, bool)> {
    let diag = lower_bands.first().ok_or_else(|| Error::InvalidInput {
        detail: format!("{label} must contain at least the main diagonal band"),
    })?;
    let n = diag.len();
    if let Some(req_n) = expected_n
        && n != req_n
    {
        return Err(Error::DimensionMismatch {
            context: format!("{label} main diagonal length"),
            expected: req_n,
            actual: n,
        });
    }
    if n == 0 {
        return Err(Error::InvalidInput {
            detail: format!("{label} must be non-empty (n >= 1)"),
        });
    }
    let bandwidth = lower_bands.len() - 1;
    if bandwidth >= n {
        return Err(Error::InvalidInput {
            detail: format!(
                "{label} has bandwidth {bandwidth} >= dimension {n}; at most {n} lower bands are valid"
            ),
        });
    }

    let mut narrow = true;
    for (k, band) in lower_bands.iter().enumerate() {
        let active_len = n - k;
        if band.len() != active_len && band.len() != n {
            return Err(Error::DimensionMismatch {
                context: format!(
                    "{label}[{k}] length (expected compact {active_len} or padded {n})"
                ),
                expected: active_len,
                actual: band.len(),
            });
        }
        let active = band.get(..active_len).ok_or_else(|| Error::InvalidInput {
            detail: format!("{label}[{k}] active slice out of bounds"),
        })?;
        // The vectorizable exponent test also catches NaN and both
        // infinities. Only wide bands need a second scan for the index.
        if with_fma(
            #[inline(always)]
            || needs_scaling(active),
        ) {
            narrow = false;
            if let Some(j) = active.iter().position(|v| !v.is_finite()) {
                return Err(Error::NonFiniteInput {
                    name: format!("{label}[{k}]"),
                    index: j,
                });
            }
        }
    }

    Ok((n, bandwidth, narrow))
}

/// Lower Cholesky factor `L` of a symmetric positive definite (SPD) banded matrix `A = L L^T`.
///
/// Stores `L` in column-major band storage using `O(n b)` memory, where `n` is the matrix
/// dimension and `b` is the lower bandwidth. Factorization runs in `O(n b^2)` time and
/// triangular solves run in `O(n b)` time with zero heap allocations in [`BandedCholesky::solve_into`].
#[derive(Debug, Clone, PartialEq)]
pub struct BandedCholesky {
    n: usize,
    bandwidth: usize,
    scale: SymmetricScale,
    /// Internally L factors C = D A D. Column-major lower band storage: entry `L[j + k, j]` lives at `j * (bandwidth + 1) + k`
    /// for `0 <= j < n` and `0 <= k <= min(bandwidth, n - 1 - j)`.
    l_data: Vec<f64>,
    /// True only for unscaled bandwidth two with all nonzero L entries
    /// in the exponent window checked by factor_penta.
    penta: bool,
}

impl BandedCholesky {
    /// Compute the banded Cholesky factorization `A = L L^T` of a symmetric positive definite
    /// banded matrix given by its lower bands.
    ///
    /// `lower_bands[0]` holds the main diagonal `A[j, j]` (`len == n`).
    /// For `k >= 1`, `lower_bands[k]` holds the `k`-th subdiagonal `A[j + k, j]` for
    /// `0 <= j < n - k`, accepting either compact length `n - k` or LAPACK/SciPy padded
    /// length `n` (where trailing entries `n - k .. n` are ignored).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if `lower_bands` is empty, `n == 0`, `bandwidth >= n`, or storage size overflows,
    /// - [`Error::DimensionMismatch`] if any subdiagonal band has length other than `n - k` or `n`,
    /// - [`Error::NonFiniteInput`] if any active entry of `lower_bands` is `NaN` or infinite,
    /// - [`Error::NotPositiveDefinite`] if a non-positive pivot is encountered, or
    /// - [`Error::NumericalInstability`] if a transformed entry loses bits, a factor
    ///   is out of range, or the bounded minor check cannot resolve a suspect pivot.
    pub fn factor(lower_bands: &[&[f64]]) -> Result<Self> {
        let (n, bandwidth, narrow) = validate_lower_bands(lower_bands, None, "lower_bands")?;
        let stride = bandwidth + 1;
        let total_len = n.checked_mul(stride).ok_or_else(|| Error::InvalidInput {
            detail: format!("banded Cholesky storage {n}x{stride} overflows usize"),
        })?;

        let diagonal = lower_bands[0];
        let scale = if !narrow && needs_scaling(diagonal) {
            SymmetricScale::from_diagonal(n, |i| diagonal[i])?
        } else {
            SymmetricScale::default()
        };
        // Both verification paths read the original bands, independent
        // of any partially written columns or trailing updates.
        let get = |i: usize, j: usize| {
            lower_bands.get(i - j).map_or(0.0, |band| {
                scale_by_pow2_exp(band[j], scale.exp(i) + scale.exp(j))
            })
        };
        let mut l_data = Vec::new();
        crate::reserve_len(&mut l_data, total_len)?;
        if bandwidth == 2 && narrow && factor_penta(lower_bands, &mut l_data, get)? {
            return Ok(Self {
                n,
                bandwidth,
                l_data,
                scale,
                penta: true,
            });
        }
        // Reload every active slot if the register kernel declined.
        l_data.clear();
        l_data.resize(total_len, 0.0);

        for (k, band) in lower_bands.iter().enumerate() {
            let active_len = n - k;
            if let Some(active) = band.get(..active_len) {
                for (j, &val) in active.iter().enumerate() {
                    if let Some(slot) = l_data.get_mut(j * stride + k) {
                        *slot = if scale.is_active() {
                            scale.entry(j + k, j, val)?
                        } else {
                            val
                        };
                    }
                }
            }
        }

        // Only the next bandwidth rows can still receive updates.
        let mut probes = filled_vec(stride, PivotProbe::default())?;

        // Right-looking column-oriented banded Cholesky: O(n b^2) time, contiguous inner AXPY.
        for j in 0..n {
            let col_j_base = j * stride;
            let diag = l_data
                .get(col_j_base)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "banded factor diagonal index out of bounds".to_owned(),
                })?;
            let original = get(j, j);
            if original <= 0.0 || !diag.is_finite() {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: j,
                    pivot_value: diag,
                });
            }
            let mut state = std::mem::take(&mut probes[j % stride]);
            let mut l_jj = if diag > 0.0 { diag.sqrt() } else { 0.0 };
            state.finish(original, l_jj);
            let certified = if state.suspect() {
                verify_pivot(&mut state, j, l_jj, get, stride, &l_data).map_err(
                    |err| match err {
                        Error::NotPositiveDefinite { pivot_index, .. } if diag < 0.0 => {
                            Error::NotPositiveDefinite {
                                pivot_index,
                                pivot_value: diag,
                            }
                        }
                        other => other,
                    },
                )?
            } else {
                None
            };
            if let Some(col) = &certified {
                l_jj = col.diagonal();
            }
            let inv_l_jj = 1.0 / l_jj;
            if !l_jj.is_finite() || !inv_l_jj.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "banded Cholesky pivot scaling became non-finite at column {j}"
                    ),
                });
            }
            if let Some(slot) = l_data.get_mut(col_j_base) {
                *slot = l_jj;
            }

            let k_max = bandwidth.min(n - 1 - j);
            if k_max == 0 {
                continue;
            }

            // Scale subdiagonal entries of column j by 1 / L[j, j].
            if let Some(sub_j) = l_data.get_mut((col_j_base + 1)..=(col_j_base + k_max)) {
                for (offset, val) in sub_j.iter_mut().enumerate() {
                    let before = *val;
                    if let Some(col) = &certified {
                        // An exact mixed minor may be zero even when the
                        // rounded trailing entry contains a residual.
                        *val = col.edge(j + 1 + offset, get)?;
                    } else {
                        *val *= inv_l_jj;
                    }
                    if !val.is_finite() || (certified.is_none() && *val == 0.0 && before != 0.0) {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "banded Cholesky subdiagonal out of range at column {j}"
                            ),
                        });
                    }
                    if scale.is_active() {
                        // factor_entry is infallible, so validate its unscaled output here.
                        checked_solution(*val, -scale.exp(j + 1 + offset))?;
                    }
                }
            }

            // Rank-1 symmetric update of trailing columns j + 1 ..= j + k_max.
            // Split `l_data` so column `j` is read-only while trailing columns are mutable.
            let split_at = (j + 1) * stride;
            let (left, right) = l_data.split_at_mut(split_at);
            let col_j =
                left.get(col_j_base..=(col_j_base + k_max))
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "banded column slice out of bounds".to_owned(),
                    })?;

            for c_off in 1..=k_max {
                let Some(&l_cj) = col_j.get(c_off) else {
                    continue;
                };
                if l_cj == 0.0 {
                    continue;
                }
                probes[(j + c_off) % stride].add(l_cj, state);
                let neg_l_cj = -l_cj;
                let update_len = k_max - c_off + 1;
                let dst_start = (c_off - 1) * stride;
                if let (Some(src), Some(dst)) = (
                    col_j.get(c_off..=(c_off + update_len - 1)),
                    right.get_mut(dst_start..(dst_start + update_len)),
                ) {
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = band_update(neg_l_cj, s, *d)?;
                    }
                }
            }
        }

        Ok(Self {
            n,
            bandwidth,
            l_data,
            scale,
            penta: false,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Lower bandwidth `b` (`L[i, j] == 0` whenever `i < j` or `i - j > b`).
    #[inline]
    #[must_use]
    pub const fn bandwidth(&self) -> usize {
        self.bandwidth
    }

    /// Retrieve factor entry `L[row, col]`, returning `0.0` outside the lower band or bounds.
    #[inline]
    #[must_use]
    pub fn factor_entry(&self, row: usize, col: usize) -> f64 {
        if row >= self.n || col >= self.n || row < col {
            return 0.0;
        }
        let k = row - col;
        if k > self.bandwidth {
            return 0.0;
        }
        let entry = self
            .l_data
            .get(col * (self.bandwidth + 1) + k)
            .copied()
            .unwrap_or(0.0);
        scale_by_pow2_exp(entry, -self.scale.exp(row))
    }

    /// Solve `A x = L L^T x = b` into a pre-allocated output slice `out`.
    ///
    /// Performs strictly zero heap allocations in `O(n b)` time.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `b.len() != self.dim()` or `out.len() != self.dim()`,
    /// - [`Error::NonFiniteInput`] if `b` contains `NaN` or infinite values, or
    /// - [`Error::NumericalInstability`] if scaling loses input bits or substitution goes out of range.
    pub fn solve_into(&self, b: &[f64], out: &mut [f64]) -> Result<()> {
        if b.len() != self.n {
            return Err(Error::DimensionMismatch {
                context: "banded Cholesky right-hand side b".to_owned(),
                expected: self.n,
                actual: b.len(),
            });
        }
        if out.len() != self.n {
            return Err(Error::DimensionMismatch {
                context: "banded Cholesky output buffer".to_owned(),
                expected: self.n,
                actual: out.len(),
            });
        }

        // Scale even for ordinary A if *any* RHS component is extreme.
        // The common shift must preserve the lowest bit of every nonzero.
        let shift = if self.scale.is_active()
            || with_fma(
                #[inline(always)]
                || needs_scaling(b),
            ) {
            validate_finite_slice(b, "b")?;
            self.scale.rhs_shift(b)?
        } else {
            if self.penta && solve_penta(&self.l_data, b, out) {
                return Ok(());
            }
            0
        };
        let scaled = self.scale.is_active() || shift != 0;
        if scaled {
            for (i, (&v, dst)) in b.iter().zip(out.iter_mut()).enumerate() {
                *dst = checked_scale(v, self.scale.exp(i) + shift)?;
            }
        } else {
            out.copy_from_slice(b);
        }
        let stride = self.bandwidth + 1;

        // Forward substitution: solve L y = b (column-oriented, contiguous AXPY).
        for j in 0..self.n {
            let base = j * stride;
            let l_jj = self
                .l_data
                .get(base)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "banded factor diagonal index out of bounds".to_owned(),
                })?;
            let yj = out.get(j).copied().ok_or_else(|| Error::InvalidInput {
                detail: "banded solve index out of bounds".to_owned(),
            })? / l_jj;
            if !yj.is_finite() || (yj == 0.0 && out[j] != 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "banded Cholesky forward substitution out of range at index {j}"
                    ),
                });
            }
            if let Some(slot) = out.get_mut(j) {
                *slot = yj;
            }
            let k_max = self.bandwidth.min(self.n - 1 - j);
            if k_max > 0 && yj != 0.0 {
                let neg_yj = -yj;
                if let (Some(l_sub), Some(dst)) = (
                    self.l_data.get((base + 1)..=(base + k_max)),
                    out.get_mut((j + 1)..=(j + k_max)),
                ) {
                    for (o, &l_val) in dst.iter_mut().zip(l_sub.iter()) {
                        *o = band_update(neg_yj, l_val, *o)?;
                    }
                }
            }
        }

        // Backward substitution: solve L^T x = y (row of L^T == column of L, contiguous dot).
        for j in (0..self.n).rev() {
            let base = j * stride;
            let k_max = self.bandwidth.min(self.n - 1 - j);
            let mut sum = out.get(j).copied().ok_or_else(|| Error::InvalidInput {
                detail: "banded solve index out of bounds".to_owned(),
            })?;
            if k_max > 0
                && let (Some(l_sub), Some(x_tail)) = (
                    self.l_data.get((base + 1)..=(base + k_max)),
                    out.get((j + 1)..=(j + k_max)),
                )
            {
                for (&l_val, &x_val) in l_sub.iter().zip(x_tail.iter()) {
                    sum = band_update(-l_val, x_val, sum)?;
                }
            }
            let l_jj = self
                .l_data
                .get(base)
                .copied()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "banded factor diagonal index out of bounds".to_owned(),
                })?;
            let xj = sum / l_jj;
            if !xj.is_finite() || (xj == 0.0 && sum != 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!("banded Cholesky back-substitution out of range at index {j}"),
                });
            }
            if let Some(slot) = out.get_mut(j) {
                *slot = xj;
            }
        }

        if scaled {
            for (i, v) in out.iter_mut().enumerate() {
                *v = checked_solution(*v, self.scale.exp(i) - shift)?;
            }
        }
        Ok(())
    }

    /// Solve with up to four iterative corrections for StatOxide's HP filter.
    ///
    /// Supply the original matrix used by [`Self::factor`], in compact or
    /// padded form. The factor retains no copy for a value-by-value check.
    /// Each correction solves `A d = b - A x` with the stored factor. The
    /// residual includes both product and addition errors, with an exact
    /// fallback for wide exponents. Stop at zero residual or when the
    /// correction is within one machine epsilon of the updated solution
    /// in infinity norm. This is a normwise test, not a componentwise bound.
    ///
    /// Time is O(n (bandwidth + 1)) per step. After warming `ws` with
    /// `Workspace::bytes_for::<f64>(2 * n)?` bytes, successful calls allocate
    /// nothing. Use [`Self::solve_into`] to skip refinement.
    ///
    /// # Errors
    ///
    /// Returns shape, input and range errors as in [`Self::factor`] and
    /// [`Self::solve_into`], [`Error::AllocationFailed`] for insufficient
    /// scratch, [`Error::NumericalInstability`] for an out-of-range residual
    /// or update, and [`Error::ConvergenceFailure`] if corrections persist.
    pub fn solve_refined_into(
        &self,
        lower_bands: &[&[f64]],
        b: &[f64],
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        let (_, width, narrow) = validate_lower_bands(lower_bands, Some(self.n), "lower_bands")?;
        if width != self.bandwidth {
            return Err(Error::DimensionMismatch {
                context: "banded refinement bandwidth".to_owned(),
                expected: self.bandwidth,
                actual: width,
            });
        }
        let len = self.n.checked_mul(2).ok_or_else(|| Error::InvalidInput {
            detail: "banded refinement workspace length overflows usize".to_owned(),
        })?;
        let (scratch, _) = ws.try_alloc::<f64>(len)?;
        let (residual, delta) = scratch.split_at_mut(self.n);
        self.solve_into(b, out)?;
        let narrow = narrow && !needs_scaling(b);
        const STEPS: usize = 4;
        for _ in 0..STEPS {
            band_residual(lower_bands, b, out, narrow && !needs_scaling(out), residual)?;
            if residual.iter().all(|&v| v == 0.) {
                return Ok(());
            }
            self.solve_into(residual, delta)?;
            let (mut step, mut size) = (0.0_f64, 0.0_f64);
            for (x, &d) in out.iter_mut().zip(delta.iter()) {
                *x += d;
                if !x.is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "banded refinement update overflowed".to_owned(),
                    });
                }
                step = step.max(d.abs());
                size = size.max(x.abs());
            }
            if step <= f64::EPSILON * size {
                return Ok(());
            }
        }
        Err(Error::ConvergenceFailure {
            algorithm: "banded Cholesky iterative refinement".to_owned(),
            iterations: STEPS,
            detail: "correction still exceeds the rounding tolerance".to_owned(),
        })
    }

    /// Solve `A x = b`, returning a newly allocated `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Propagates all validation and numerical errors from [`BandedCholesky::solve_into`].
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut out = filled_vec(self.n, 0.0_f64)?;
        self.solve_into(b, &mut out)?;
        Ok(out)
    }

    /// Compute the exact log-determinant `ln(det(A)) = 2 * sum_j ln(L[j, j])`.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let stride = self.bandwidth + 1;
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in 0..self.n {
            if let Some(&l_jj) = self.l_data.get(j * stride) {
                neumaier_add(&mut sum, &mut comp, l_jj.ln());
            }
        }
        2.0 * (sum + comp) + self.scale.log_det_correction()
    }
}

// In the narrow window every product has low bit >= -904 and magnitude
// < 2^802. Even 2^64 terms leave headroom for error-free TwoProd and
// TwoSum. Accumulate their tails separately so cancellation of the high
// parts does not erase the residual. Otherwise round the full row once.
fn band_residual(
    bands: &[&[f64]],
    b: &[f64],
    x: &[f64],
    narrow: bool,
    residual: &mut [f64],
) -> Result<()> {
    use linearspan_core::{exact::sum_triple_products, two_prod};
    with_fma(
        #[inline(always)]
        || {
            let width = bands.len() - 1;
            for (i, r) in residual.iter_mut().enumerate() {
                let start = i.saturating_sub(width);
                let end = i + bands.len().min(x.len() - i);
                let terms = (start..end).map(|j| (-bands[i.abs_diff(j)][i.min(j)], x[j]));
                *r = if narrow {
                    let (mut hi, mut lo) = (b[i], 0.);
                    for (a, v) in terms {
                        let (p, e) = two_prod(a, v);
                        let (sum, tail) = two_sum(hi, p);
                        hi = sum;
                        lo += tail + e;
                    }
                    hi + lo
                } else {
                    let rhs = std::iter::once([b[i], 1., 1.]);
                    sum_triple_products(rhs.chain(terms.map(|(a, v)| [a, v, 1.])))?
                };
            }
            Ok(())
        },
    )
}

/// Solve a symmetric positive definite banded linear system `A x = b` in `O(n b^2)` time
/// and `O(n b)` memory.
///
/// Accepts both compact (`n - k`) and LAPACK/SciPy padded (`n`) lower-band slices.
///
/// # Errors
///
/// Returns dimension, finiteness, positive-definiteness, or numerical instability errors
/// from [`BandedCholesky::factor`] and [`BandedCholesky::solve`].
pub fn solve_banded_spd(lower_bands: &[&[f64]], b: &[f64]) -> Result<Vec<f64>> {
    let diag = lower_bands.first().ok_or_else(|| Error::InvalidInput {
        detail: "lower_bands must contain at least the main diagonal band".to_owned(),
    })?;
    if b.len() != diag.len() {
        return Err(Error::DimensionMismatch {
            context: "solve_banded_spd right-hand side b".to_owned(),
            expected: diag.len(),
            actual: b.len(),
        });
    }
    let factor = BandedCholesky::factor(lower_bands)?;
    factor.solve(b)
}

// Compute Z[i,j] * (D B D)[i,j] with both binary shifts applied together.
// B need not be SPD. In particular D B D itself can exceed the f64 range
// even though its product with Z is finite. Never materialize it separately.
fn trace_term(z: f64, b: f64, shift: i32) -> Result<f64> {
    if z == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let product = z * b;
    if product.is_normal() {
        return checked_solution(product, shift);
    }
    let ez = pow2_exponent(z);
    let eb = pow2_exponent(b);
    checked_solution(
        scale_by_pow2_exp(z, -ez) * scale_by_pow2_exp(b, -eb),
        shift + ez + eb,
    )
}

/// Compute the exact trace `tr(A^{-1} B)` for an SPD banded matrix `A = L L^T` and a
/// symmetric banded matrix `B` via the Takahashi (1973) banded inverse recursion without
/// forming the dense inverse `A^{-1}`.
///
/// Runs in `O(n b * max(b, b_B))` time (exact `O(n b^2)` when `b_B <= b`) and uses only
/// `O(max(b, b_B)^2)` rolling scratch memory.
///
/// `b_lower_bands` follows the same lower-band convention as [`BandedCholesky::factor`],
/// accepting both compact (`n - k`) and LAPACK/SciPy padded (`n`) subdiagonal slices.
/// Passing `b_lower_bands = &[&vec![1.0; n]]` computes `tr(A^{-1})`.
///
/// # Errors
///
/// Returns:
/// - [`Error::InvalidInput`] if `b_lower_bands` is empty, has bandwidth `>= n`, or scratch size overflows,
/// - [`Error::DimensionMismatch`] if `b_lower_bands` dimensions do not match `factor.dim()`,
/// - [`Error::NonFiniteInput`] if any active entry of `b_lower_bands` is `NaN` or infinite,
/// - [`Error::AllocationFailed`] if scratch storage cannot be allocated, or
/// - [`Error::NumericalInstability`] if a recursion entry or trace term is out of range.
pub fn banded_spd_trace_ainv_b(factor: &BandedCholesky, b_lower_bands: &[&[f64]]) -> Result<f64> {
    banded_spd_trace_ainv_b_with_workspace(factor, b_lower_bands, &mut Workspace::new())
}

/// Compute [`banded_spd_trace_ainv_b`] using reusable scratch for StatOxide's
/// HP filter and smoothing spline effective degrees of freedom calculations.
///
/// With `w = 1 + max(factor.bandwidth(), b_lower_bands.len() - 1)`, successful
/// calls allocate nothing once `ws` holds `Workspace::bytes_for::<f64>(w * w)?`
/// bytes. Smaller workspaces grow on demand. Prior scratch contents are ignored.
/// For an unscaled pentadiagonal factor and a bandwidth of at most two
/// in B, the recursion can run entirely in registers.
///
/// # Errors
///
/// Returns the same validation, allocation and numerical errors as
/// [`banded_spd_trace_ainv_b`]. Validation precedes workspace growth.
pub fn banded_spd_trace_ainv_b_with_workspace(
    factor: &BandedCholesky,
    b_lower_bands: &[&[f64]],
    ws: &mut Workspace,
) -> Result<f64> {
    let n = factor.dim();
    let (_, b_b, narrow) = validate_lower_bands(b_lower_bands, Some(n), "b_lower_bands")?;

    let b_a = factor.bandwidth();
    let b_eff = b_a.max(b_b);
    let stride_l = b_a + 1;
    let window = b_eff + 1;
    let ring_len = window
        .checked_mul(window)
        .ok_or_else(|| Error::InvalidInput {
            detail: format!("Takahashi rolling buffer {window}x{window} overflows usize"),
        })?;

    // Rolling window of Z = C^{-1} lower-band columns:
    // active column `c` in `[j, min(j + b_eff, n - 1)]` maps to `slot = c % window`,
    // storing `Z[c + d, c]` at `z_ring[slot * window + d]` for `0 <= d <= b_eff`.
    // Both bandwidths are < n, so window <= n. All offsets are below window².
    // Descending traversal writes every active entry before its first read.
    let (z_ring, _) = ws.try_alloc::<f64>(ring_len)?;
    // Warm the same workspace even if a later call needs the ring.
    if factor.penta
        && b_b <= 2
        && narrow
        && let Some(trace) = trace_penta(&factor.l_data, b_lower_bands)
    {
        return Ok(trace);
    }

    let mut trace_sum = 0.0_f64;
    let mut trace_comp = 0.0_f64;

    for j in (0..n).rev() {
        let base_l = j * stride_l;
        let l_jj = factor
            .l_data
            .get(base_l)
            .copied()
            .ok_or_else(|| Error::InvalidInput {
                detail: "banded factor diagonal index out of bounds".to_owned(),
            })?;
        let inv_l_jj = 1.0 / l_jj;
        let k_max_l = b_a.min(n - 1 - j);
        let k_max_z = b_eff.min(n - 1 - j);
        let slot_j = j % window;
        let row_j_offset = slot_j * window;

        // Off-diagonal entries Z[j + k, j] for k = 1..=k_max_z:
        //   Z[j + k, j] = -(1 / L[j, j]) * sum_{m=1}^{k_max_l} L[j + m, j] * Z[j + m, j + k]
        // Every referenced column (j + m or j + k) is strictly > j, so slot_j is never read.
        for k in 1..=k_max_z {
            let mut acc = 0.0_f64;
            let col_jk_offset = ((j + k) % window) * window;
            for m in 1..=k_max_l {
                let l_mj = factor.l_data[base_l + m];
                let z_idx = if m >= k {
                    col_jk_offset + (m - k)
                } else {
                    ((j + m) % window) * window + (k - m)
                };
                let z_mk = z_ring[z_idx];
                acc = band_update(l_mj, z_mk, acc)?;
            }
            let z_jk = -acc * inv_l_jj;
            if !z_jk.is_finite() || (z_jk == 0.0 && acc != 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "Takahashi recursion produced out-of-range entry Z[{}, {j}]",
                        j + k
                    ),
                });
            }
            z_ring[row_j_offset + k] = z_jk;
        }

        // Diagonal entry Z[j, j]:
        //   Z[j, j] = (1 / L[j, j]) * (1 / L[j, j] - sum_{m=1}^{k_max_l} L[j + m, j] * Z[j + m, j])
        let mut diag_rhs = inv_l_jj;
        for m in 1..=k_max_l {
            let l_mj = factor.l_data[base_l + m];
            let z_mj = z_ring[row_j_offset + m];
            diag_rhs = band_update(-l_mj, z_mj, diag_rhs)?;
        }
        let z_jj = diag_rhs * inv_l_jj;
        if !z_jj.is_finite() || z_jj <= 0.0 {
            return Err(Error::NumericalInstability {
                detail: format!("Takahashi recursion produced out-of-range diagonal Z[{j}, {j}]"),
            });
        }
        z_ring[row_j_offset] = z_jj;

        // For each validated band k, j < n - k. Count symmetric off-diagonals twice.
        let ej = factor.scale.exp(j);
        let diagonal = trace_term(z_jj, b_lower_bands[0][j], 2 * ej)?;
        neumaier_add(&mut trace_sum, &mut trace_comp, diagonal);
        let k_max_b = b_b.min(n - 1 - j);
        for k in 1..=k_max_b {
            let term = trace_term(
                z_ring[row_j_offset + k],
                b_lower_bands[k][j],
                1 + ej + factor.scale.exp(j + k),
            )?;
            neumaier_add(&mut trace_sum, &mut trace_comp, term);
        }
    }

    let trace = trace_sum + trace_comp;
    if !trace.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "Takahashi trace accumulation produced non-finite result".to_owned(),
        });
    }
    Ok(trace)
}

// A refinement of the input exponent window for the register kernels.
// Require 2^-128 <= x < 2^128 for a positive magnitude. A biased
// exponent outside [895,1151) includes subnormals, infinities and NaNs.
// Any failed guard retries the checked kernel in the original coordinates.
#[inline]
fn in_window(x: f64) -> bool {
    (x.to_bits() >> 52).wrapping_sub(1023 - 128) < 256
}

// The register kernel has a nonzero first subdiagonal throughout this
// prefix. Its leading block is connected, so the full inverse row used
// by PivotProbe::verify can be computed directly without graph discovery.
// For L^T z = e_j each row has at most two terms above the diagonal.
// Preserve the same order and factor of two as the general probe.
#[cold]
fn penta_inverse_bound(diag: &[f64], columns: &[f64], root: f64) -> f64 {
    let (mut z1, mut z2) = (root.recip(), 0.);
    let mut bound = z1 * diag[columns.len() / 3].sqrt();
    for (&[d, u, v], &original) in columns.as_chunks::<3>().0.iter().zip(diag).rev() {
        let z = (-v).mul_add(z2, (-u).mul_add(z1, 0.)) / d;
        bound += z.abs() * original.sqrt();
        (z1, z2) = (z, z1);
    }
    2. * bound
}

// Leading 3x3 Schur front has rows [s,t,r], [t,a,b], [r,b,c].
// Advance it with the outer product of (t,r) divided by s. The next
// column needs only 1/s, so sqrt(s) leaves the elimination recurrence.
// Store the ordinary Cholesky factor and keep both pivot probes.
// The two extra screens only select a kernel. The shared minor check
// still decides disputed signs, and the full kernel handles corrections.
fn factor_penta(
    bands: &[&[f64]],
    columns: &mut Vec<f64>,
    get: impl Fn(usize, usize) -> f64 + Copy,
) -> Result<bool> {
    const MIN_RATIO: f64 = 1.0 / 4096.0;
    const MAX_GROWTH: f64 = 1024.0;
    with_fma(
        #[inline(always)]
        || {
            let diagonal = bands[0];
            let n = diagonal.len();
            let first = &bands[1][..n - 1];
            let second = &bands[2][..n - 2];
            let (mut signed, mut absolute, mut far_signed, mut far_absolute) = (0.0, 0.0, 0.0, 0.0);
            let (mut s, mut t, mut a) = (diagonal[0], first[0], diagonal[1]);
            for (j, &original) in diagonal.iter().enumerate() {
                let r = second.get(j).copied().unwrap_or(0.0);
                if original <= 0.0 || s < original * MIN_RATIO {
                    return Ok(false);
                }
                let inv = 1.0 / s;
                let root = s.sqrt();
                // A Newton step gives the reciprocal of the stored root to
                // working precision without another division. Neither the
                // estimate nor the correction affects the next pivot.
                let estimate = root * inv;
                let inv_root = estimate.mul_add((-root).mul_add(estimate, 1.0), estimate);
                let u = t * inv_root;
                let v = r * inv_root;
                if !in_window(root)
                    || (!in_window(u.abs()) && j + 1 < n)
                    || (!in_window(v.abs()) && j + 2 < n)
                {
                    return Ok(false);
                }
                // Nonzero t and r now lie between 2^-257 and 2^257 in
                // magnitude. All three products are normal or exactly zero.
                let c = diagonal.get(j + 2).copied().unwrap_or(0.0);
                let b = first.get(j + 1).copied().unwrap_or(0.0);
                let next_s = (-t * t).mul_add(inv, a);
                let next_t = (-t * r).mul_add(inv, b);
                let next_a = (-r * r).mul_add(inv, c);
                // Retry if a local cofactor risks losing twelve bits.
                // A nearly zero mixed minor can carry a large trace weight.
                let ra = r * a;
                let rb = r * b;
                if next_t.abs() < b.abs() * MIN_RATIO
                    || t.mul_add(b, -ra).abs() < ra.abs() * MIN_RATIO
                    || t.mul_add(c, -rb).abs() < rb.abs() * MIN_RATIO
                {
                    return Ok(false);
                }
                // Every preceding first subdiagonal was nonzero. Hence j
                // is a valid chain length for the absolute growth bound.
                let mut probe = PivotProbe::from_sums(signed, absolute, j);
                probe.finish(original, root);
                // Recompute in the ordinary Cholesky order well before
                // signed growth reaches the probe's verification threshold.
                if probe.multipliers().0.abs() > MAX_GROWTH {
                    return Ok(false);
                }
                let (p, mut q) = probe.multipliers();
                if probe.suspect() {
                    let bound = if j < MAX_ORDER && p.is_finite() {
                        penta_inverse_bound(diagonal, columns, root)
                    } else {
                        f64::INFINITY
                    };
                    if bound < PROBE_LIMIT {
                        q = bound;
                    } else {
                        if verify_pivot(&mut probe, j, root, get, 3, columns)?.is_some() {
                            return Ok(false);
                        }
                        q = probe.multipliers().1;
                    }
                }
                signed = far_signed + u * p;
                absolute = far_absolute + u.abs() * q;
                far_signed = v * p;
                far_absolute = v.abs() * q;
                columns.extend_from_slice(&[root, u, v]);
                (s, t, a) = (next_s, next_t, next_a);
            }
            Ok(true)
        },
    )
}

// T = L diag(L)^-1 has unit diagonal. Solve T r = b, then
// T^T x = diag(L)^-2 r. Work from the original L so neither substitution
// needs cached reciprocals. Bounds on L imply |Tij| <= 2^256, and
// a nonzero entry is at least 2^-256. All products of two entries with
// a retained r or x are thus safely within the binary64 exponent range.
// Fall back on a zero, a large cancellation or a range excursion.
fn solve_penta(l: &[f64], b: &[f64], out: &mut [f64]) -> bool {
    with_fma(
        #[inline(always)]
        || {
            let (columns, _) = l.as_chunks::<3>();
            let (mut u, mut v, mut lag) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut r1, mut r2) = (0.0, 0.0);
            for ((&[d, a, c], &rhs), slot) in columns.iter().zip(b).zip(out.iter_mut()) {
                let inv = 1.0 / d;
                let partial = (-lag).mul_add(r2, rhs);
                let r = (-u).mul_add(r1, partial);
                if !in_window(r.abs())
                    || r.abs() < (64.0 * f64::EPSILON) * (rhs.abs() + partial.abs())
                {
                    return false;
                }
                *slot = r * (inv * inv);
                (u, v, lag) = (a * inv, c * inv, v);
                (r1, r2) = (r, r1);
            }
            let (mut x1, mut x2) = (0.0, 0.0);
            for (&[d, a, c], slot) in columns.iter().zip(out.iter_mut()).rev() {
                let inv = 1.0 / d;
                let partial = (-c * inv).mul_add(x2, *slot);
                let x = (-a * inv).mul_add(x1, partial);
                if !in_window(x.abs())
                    || x.abs() < (64.0 * f64::EPSILON) * (slot.abs() + partial.abs())
                {
                    return false;
                }
                *slot = x;
                (x1, x2) = (x, x1);
            }
            true
        },
    )
}

// Takahashi on the same unit triangular factor as solve_penta. Only the
// symmetric 2x2 trailing block of Z = A^-1 is live across columns. The
// two off-diagonals p and q are -Z_tail times the column of T below 1.
// The non-propagated q comes from two products with exponents >= -384,
// so its smallest possible nonzero bit is >= 2^-488. Even multiplying
// it by the smallest admitted B entry (2^-400) stays normal.
fn trace_penta(l: &[f64], b: &[&[f64]]) -> Option<f64> {
    with_fma(
        #[inline(always)]
        || {
            let (mut sum, mut comp) = ([0.0_f64; 3], [0.0_f64; 3]);
            let n = b[0].len();
            let first = b.get(1).map_or(&[][..], |e| &e[..n - 1]);
            let second = b.get(2).map_or(&[][..], |f| &f[..n - 2]);
            let (columns, _) = l.as_chunks::<3>();
            let last = columns.len() - 1;
            let top = 1.0 / columns[last][0];
            let (mut z11, mut z21, mut z22) = (top * top, 0.0, 0.0);
            if !in_window(z11) {
                return None;
            }
            sum[0] = z11 * b[0][last];
            let mut magnitude = sum[0].abs();
            for j in (0..last).rev() {
                let [d, a, c] = columns[j];
                let inv = 1.0 / d;
                let u = -a * inv;
                let v = -c * inv;
                let p = u.mul_add(z11, v * z21);
                let q = u.mul_add(z21, v * z22);
                let z = u.mul_add(p, v.mul_add(q, inv * inv));
                if !in_window(p.abs()) || !in_window(z) {
                    return None;
                }
                let terms = [
                    z * b[0][j],
                    p * first.get(j).copied().unwrap_or(0.0),
                    q * second.get(j).copied().unwrap_or(0.0),
                ];
                magnitude += terms[0].abs() + 2.0 * (terms[1].abs() + terms[2].abs());
                // Keep the rounding error of each band separately before
                // counting the mirrored off-diagonal terms twice.
                for k in 0..3 {
                    let (next, error) = two_sum(sum[k], terms[k]);
                    comp[k] += error;
                    sum[k] = next;
                }
                (z11, z21, z22) = (z, p, z11);
            }
            let [mut total, s1, s2] = sum;
            let [mut correction, c1, c2] = comp;
            for t in [2.0 * s1, 2.0 * c1, 2.0 * s2, 2.0 * c2] {
                neumaier_add(&mut total, &mut correction, t);
            }
            // For strongly cancelling indefinite B retain the original
            // product and reduction order, even if all terms fit in range.
            let trace = total + correction;
            (trace.is_finite() && magnitude <= 256.0 * trace.abs()).then_some(trace)
        },
    )
}

#[cold]
fn verify_pivot(
    probe: &mut PivotProbe,
    j: usize,
    root: f64,
    get: impl Fn(usize, usize) -> f64,
    stride: usize,
    l: &[f64],
) -> Result<Option<CertifiedColumn>> {
    probe.verify(j, root, get, |r, c| {
        if r - c < stride {
            l[c * stride + (r - c)]
        } else {
            0.0
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        BandedCholesky, banded_spd_trace_ainv_b, banded_spd_trace_ainv_b_with_workspace,
        solve_banded_spd,
    };
    use linearspan_core::{Error, Workspace, l2_norm};

    /// Construct dense symmetric matrix (row-major) from lower bands.
    fn bands_to_dense(lower_bands: &[&[f64]]) -> Vec<f64> {
        let n = lower_bands[0].len();
        let mut a = vec![0.0_f64; n * n];
        for (k, band) in lower_bands.iter().enumerate() {
            for j in 0..(n - k) {
                let v = band[j];
                a[(j + k) * n + j] = v;
                a[j * n + (j + k)] = v;
            }
        }
        a
    }

    /// Reference dense Cholesky A = L L^T (row-major lower triangle).
    fn dense_cholesky(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    assert!(sum > 0.0, "reference matrix not SPD at {i}");
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        l
    }

    fn dense_chol_solve(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = b[i];
            for j in 0..i {
                sum -= l[i * n + j] * y[j];
            }
            y[i] = sum / l[i * n + i];
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= l[j * n + i] * x[j];
            }
            x[i] = sum / l[i * n + i];
        }
        x
    }

    fn dense_inverse_from_chol(l: &[f64], n: usize) -> Vec<f64> {
        let mut inv = vec![0.0_f64; n * n];
        let mut e = vec![0.0_f64; n];
        for col in 0..n {
            e.fill(0.0);
            e[col] = 1.0;
            let x = dense_chol_solve(l, n, &e);
            for row in 0..n {
                inv[row * n + col] = x[row];
            }
        }
        inv
    }

    /// Build Hodrick-Prescott pentadiagonal SPD matrix A = I + lambda * D2^T D2 (compact lower bands).
    fn hp_filter_bands(n: usize, lambda: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        assert!(n >= 4);
        let mut d0 = vec![1.0; n];
        let mut d1 = vec![0.0; n - 1];
        let mut d2 = vec![0.0; n - 2];
        // Each row r of D2 (0 <= r < n - 2) has entries [1, -2, 1] at columns [r, r+1, r+2].
        for r in 0..(n - 2) {
            d0[r] += lambda * 1.0;
            d0[r + 1] += lambda * 4.0;
            d0[r + 2] += lambda * 1.0;

            d1[r] += lambda * (-2.0);
            d1[r + 1] += lambda * (-2.0);

            d2[r] += lambda * 1.0;
        }
        (d0, d1, d2)
    }

    fn banded_matvec(lower_bands: &[&[f64]], x: &[f64]) -> Vec<f64> {
        let n = lower_bands[0].len();
        let mut y = vec![0.0_f64; n];
        for j in 0..n {
            y[j] += lower_bands[0][j] * x[j];
        }
        for (k, band) in lower_bands.iter().enumerate().skip(1) {
            for j in 0..(n - k) {
                let v = band[j];
                y[j + k] += v * x[j];
                y[j] += v * x[j + k];
            }
        }
        y
    }

    #[test]
    fn refined_hp_matches_high_precision_samples_and_ignores_padding() {
        let n = 250;
        let (diag, mut near, mut far) = hp_filter_bands(n, 14400.);
        let bands: &[&[f64]] = &[&diag, &near, &far];
        let factor = BandedCholesky::factor(bands).unwrap();
        let y: Vec<_> = (0..n).map(|i| 10. + (i as f64 / 8.).sin()).collect();
        let mut x = vec![0.; n];
        let mut ws = Workspace::new();
        factor
            .solve_refined_into(bands, &y, &mut x, &mut ws)
            .unwrap();
        // Gaussian elimination at 85 decimal digits on I + 14400 D2^T D2
        // with the binary64 RHS, sampling both ends and the probe boundary.
        for (i, reference) in [
            (0, 10.753167209585548),
            (1, 10.73226676187535),
            (20, 10.190065481964043),
            (49, 9.933224073909953),
            (63, 10.214078743967859),
            (64, 10.212888720657721),
            (124, 10.045870851075472),
            (168, 10.182869174548891),
            (212, 10.281407744861644),
            (248, 9.12537574004659),
            (249, 9.08957504514831),
        ] {
            assert!((x[i] - reference).abs() < 1e-13, "row {i}");
        }
        near.push(f64::NAN);
        far.extend([f64::INFINITY, f64::NEG_INFINITY]);
        let padded: &[&[f64]] = &[&diag, &near, &far];
        let mut other = vec![f64::NAN; n];
        factor
            .solve_refined_into(padded, &y, &mut other, &mut ws)
            .unwrap();
        assert_eq!(x, other);
        factor
            .solve_refined_into(padded, &[10.; 250], &mut other, &mut ws)
            .unwrap();
        assert_eq!(other, [10.; 250]);
    }

    #[test]
    fn penta_inverse_bound_agrees_with_the_full_triangular_probe() {
        use linearspan_core::minor::{MAX_ORDER, PROBE_LIMIT, PivotProbe};
        let (diag, near, far) = hp_filter_bands(MAX_ORDER, 1600.);
        let bands: &[&[f64]] = &[&diag, &near, &far];
        let factor = BandedCholesky::factor(bands).unwrap();
        assert!(factor.penta);
        for j in [0, 1, 2, 15, MAX_ORDER - 1] {
            let root = factor.factor_entry(j, j);
            let mut probe = PivotProbe::from_sums(0., PROBE_LIMIT * root, j);
            probe.finish(diag[j], root);
            assert!(probe.suspect());
            let get = |i: usize, k: usize| bands.get(i - k).map_or(0., |b| b[k]);
            assert!(
                super::verify_pivot(&mut probe, j, root, get, 3, &factor.l_data)
                    .unwrap()
                    .is_none()
            );
            let actual = super::penta_inverse_bound(&diag, &factor.l_data[..3 * j], root);
            assert_eq!(actual.to_bits(), probe.multipliers().1.to_bits());
        }
    }

    #[test]
    fn refinement_validates_the_original_bands_and_rejects_nonconvergence() {
        let d = [4., 4.];
        let bands: &[&[f64]] = &[&d, &[-1.]];
        let factor = BandedCholesky::factor(bands).unwrap();
        let mut ws = Workspace::new();
        let mut out = [7.; 2];
        for bad in [&[&d[..]][..], &[&d[..], &[][..]][..]] {
            assert!(matches!(
                factor.solve_refined_into(bad, &d, &mut out, &mut ws),
                Err(Error::DimensionMismatch { .. })
            ));
        }
        assert!(matches!(
            factor.solve_refined_into(&[&d, &[f64::NAN]], &d, &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(matches!(
            factor.solve_refined_into(bands, &[1.], &mut out, &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            factor.solve_refined_into(bands, &[1., f64::INFINITY], &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert_eq!(out, [7.; 2]);
        // A factor for I cannot contract corrections for 3I.
        let unit = BandedCholesky::factor(&[&[1.; 2]]).unwrap();
        assert!(matches!(
            unit.solve_refined_into(&[&[3.; 2]], &d, &mut out, &mut ws),
            Err(Error::ConvergenceFailure { .. })
        ));
        for scale in [2.0_f64.powi(800), 2.0_f64.powi(-800)] {
            let diag = [scale; 2];
            let scaled = BandedCholesky::factor(&[&diag]).unwrap();
            scaled
                .solve_refined_into(&[&diag], &diag, &mut out, &mut ws)
                .unwrap();
            assert_eq!(out, [1.; 2]);
        }
    }

    #[test]
    fn hp_filter_pentadiagonal_n40_matches_dense_and_preserves_linear_trend() {
        let n = 40;
        let lambda = 1600.0;
        let (d0, d1, d2) = hp_filter_bands(n, lambda);
        let compact: [&[f64]; 3] = [&d0, &d1, &d2];

        // Also test LAPACK/SciPy padded format with non-zero sentinel values in unused trailing slots!
        let mut d1_pad = d1.clone();
        d1_pad.push(999_999.0);
        let mut d2_pad = d2.clone();
        d2_pad.extend_from_slice(&[888_888.0, -777_777.0]);
        let padded: [&[f64]; 3] = [&d0, &d1_pad, &d2_pad];

        let y: Vec<f64> = (0..n)
            .map(|t| 10.0 + 0.5 * (t as f64) + 3.0 * ((t as f64) * 0.4).sin())
            .collect();

        let factor_compact = BandedCholesky::factor(&compact).unwrap();
        let factor_padded = BandedCholesky::factor(&padded).unwrap();
        assert_eq!(factor_compact, factor_padded);

        let x_banded = solve_banded_spd(&compact, &y).unwrap();
        let x_padded = solve_banded_spd(&padded, &y).unwrap();
        assert_eq!(x_banded, x_padded);

        let a_dense = bands_to_dense(&compact);
        let l_dense = dense_cholesky(&a_dense, n);
        let x_dense = dense_chol_solve(&l_dense, n, &y);

        let max_err = x_banded
            .iter()
            .zip(x_dense.iter())
            .map(|(&xb, &xd)| (xb - xd).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err <= 1e-11, "HP n=40 max error vs dense: {max_err:e}");

        // Verify log_det matches dense Cholesky
        let log_det_dense: f64 = 2.0 * (0..n).map(|i| l_dense[i * n + i].ln()).sum::<f64>();
        assert!((factor_compact.log_det() - log_det_dense).abs() <= 1e-11);

        // Verify linear trend fixed point: HP(alpha + beta * t) == alpha + beta * t
        let linear: Vec<f64> = (0..n).map(|t| 3.5 - 1.25 * (t as f64)).collect();
        let mut out = vec![0.0; n];
        factor_compact.solve_into(&linear, &mut out).unwrap();
        let lin_err = out
            .iter()
            .zip(linear.iter())
            .map(|(&o, &l)| (o - l).abs())
            .fold(0.0_f64, f64::max);
        assert!(lin_err <= 1e-11, "HP linear fixed-point error: {lin_err:e}");
    }

    #[test]
    fn hp_filter_large_n100000_accuracy_linear_fixed_point_and_trace() {
        let n = 100_000;
        let lambda = 1600.0;
        let (d0, d1, d2) = hp_filter_bands(n, lambda);
        let bands: [&[f64]; 3] = [&d0, &d1, &d2];

        let y: Vec<f64> = (0..n)
            .map(|t| 2.0 + 0.001 * (t as f64) + ((t as f64) * 0.05).sin())
            .collect();

        let factor = BandedCholesky::factor(&bands).unwrap();
        let x = factor.solve(&y).unwrap();

        let ax = banded_matvec(&bands, &x);
        let res: Vec<f64> = y
            .iter()
            .zip(ax.iter())
            .map(|(&yi, &axi)| yi - axi)
            .collect();
        let rel_res = l2_norm(&res) / l2_norm(&y);
        assert!(
            rel_res <= 1e-11,
            "HP n=100_000 relative residual: {rel_res:e}"
        );

        // Verify linear trend fixed point at n = 100_000: HP(alpha + beta * t) == alpha + beta * t
        let linear: Vec<f64> = (0..n).map(|t| 5.0 - 0.002 * (t as f64)).collect();
        let mut lin_out = vec![0.0_f64; n];
        factor.solve_into(&linear, &mut lin_out).unwrap();
        let lin_diff: Vec<f64> = lin_out
            .iter()
            .zip(linear.iter())
            .map(|(&o, &l)| o - l)
            .collect();
        let lin_rel_err = l2_norm(&lin_diff) / l2_norm(&linear);
        assert!(
            lin_rel_err <= 1e-11,
            "HP n=100_000 linear fixed-point relative error: {lin_rel_err:e}"
        );

        // tr(A^{-1} A) == n
        let tr_id = banded_spd_trace_ainv_b(&factor, &bands).unwrap();
        assert!(
            ((tr_id - (n as f64)) / (n as f64)).abs() <= 1e-11,
            "tr(A^-1 A) = {tr_id}, expected {n}"
        );

        // Effective degrees of freedom tr(A^{-1}) lies strictly in (2, n)
        let ones = vec![1.0_f64; n];
        let edf = banded_spd_trace_ainv_b(&factor, &[&ones]).unwrap();
        assert!(edf > 2.0 && edf < (n as f64), "unexpected HP edf {edf}");
    }

    #[test]
    fn takahashi_trace_matches_explicit_dense_inverse_for_b1_b2_b3_b5() {
        let n = 22;
        let mut ws = Workspace::new();
        for b_a in [1_usize, 2, 3, 5] {
            // Build strictly diagonally dominant SPD banded matrix A with bandwidth b_a
            let mut a_vecs: Vec<Vec<f64>> = Vec::with_capacity(b_a + 1);
            a_vecs.push((0..n).map(|j| 12.0 + 0.25 * (j as f64)).collect());
            for k in 1..=b_a {
                let band: Vec<f64> = (0..(n - k))
                    .map(|j| {
                        let sign = if (j + k) % 2 == 0 { 1.0 } else { -1.0 };
                        sign * (0.6 / (k as f64)) * (1.0 + 0.1 * ((j as f64).sin()))
                    })
                    .collect();
                a_vecs.push(band);
            }
            let a_slices: Vec<&[f64]> = a_vecs.iter().map(Vec::as_slice).collect();
            let factor = BandedCholesky::factor(&a_slices).unwrap();

            let a_dense = bands_to_dense(&a_slices);
            let l_dense = dense_cholesky(&a_dense, n);
            let a_inv = dense_inverse_from_chol(&l_dense, n);

            // Verify banded solve matches dense Cholesky solve for b_a in {1, 2, 3, 5}
            let rhs: Vec<f64> = (0..n).map(|j| ((j as f64) * 0.5 + 0.2).cos()).collect();
            let x_banded = factor.solve(&rhs).unwrap();
            let x_dense = dense_chol_solve(&l_dense, n, &rhs);
            let max_solve_err = x_banded
                .iter()
                .zip(x_dense.iter())
                .map(|(&xb, &xd)| (xb - xd).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_solve_err <= 1e-12,
                "solve mismatch for b_a={b_a}: {max_solve_err:e}"
            );

            // Verify factor_entry matches dense Cholesky factor
            for i in 0..n {
                for j in 0..n {
                    assert!(
                        (factor.factor_entry(i, j) - l_dense[i * n + j]).abs() <= 1e-12,
                        "L[{i}, {j}] mismatch for b={b_a}"
                    );
                }
            }

            // Test B with bandwidth b_b in {0, b_a, b_a + 1} (including b_b > b_a!)
            for b_b in [0_usize, b_a, b_a + 1] {
                let mut b_vecs: Vec<Vec<f64>> = Vec::with_capacity(b_b + 1);
                b_vecs.push(
                    (0..n)
                        .map(|j| 1.5 + 0.3 * ((j as f64) * 0.7).cos())
                        .collect(),
                );
                for k in 1..=b_b {
                    let band: Vec<f64> = (0..(n - k))
                        .map(|j| ((j as f64) * 0.4 + (k as f64)).sin())
                        .collect();
                    b_vecs.push(band);
                }
                let b_slices: Vec<&[f64]> = b_vecs.iter().map(Vec::as_slice).collect();
                let b_dense = bands_to_dense(&b_slices);

                let mut tr_exact = 0.0_f64;
                for i in 0..n {
                    for j in 0..n {
                        tr_exact += a_inv[i * n + j] * b_dense[j * n + i];
                    }
                }

                let tr_takahashi = banded_spd_trace_ainv_b(&factor, &b_slices).unwrap();
                let window = b_a.max(b_b) + 1;
                let (scratch, _) = ws.try_alloc::<f64>(window * window).unwrap();
                scratch.fill(f64::NAN);
                let capacity = ws.capacity_bytes();
                let tr_reused =
                    banded_spd_trace_ainv_b_with_workspace(&factor, &b_slices, &mut ws).unwrap();
                assert_eq!(tr_reused.to_bits(), tr_takahashi.to_bits());
                let tol = 1e-11 * tr_exact.abs().max(1.0);
                assert!(
                    (tr_takahashi - tr_exact).abs() <= tol,
                    "b_a={b_a}, b_b={b_b}: takahashi={tr_takahashi:.15e}, exact={tr_exact:.15e}"
                );

                // Verify LAPACK/SciPy padded B bands with trailing sentinels give identical trace.
                let b_padded_vecs: Vec<Vec<f64>> = b_vecs
                    .iter()
                    .map(|v| {
                        let mut p = v.clone();
                        p.resize(n, f64::NAN);
                        p
                    })
                    .collect();
                let b_padded_slices: Vec<&[f64]> =
                    b_padded_vecs.iter().map(Vec::as_slice).collect();
                let tr_padded = banded_spd_trace_ainv_b(&factor, &b_padded_slices).unwrap();
                assert_eq!(tr_takahashi, tr_padded);
                let tr_reused_padded =
                    banded_spd_trace_ainv_b_with_workspace(&factor, &b_padded_slices, &mut ws)
                        .unwrap();
                assert_eq!(tr_reused_padded.to_bits(), tr_reused.to_bits());
                assert_eq!(ws.capacity_bytes(), capacity);
            }
        }

        // Also test diagonal (b_a = 0) and 1x1 edge cases
        let diag_factor = BandedCholesky::factor(&[&[2.0, 4.0, 8.0]]).unwrap();
        let diag_sol = diag_factor.solve(&[6.0, 12.0, 16.0]).unwrap();
        for (&got, &exp) in diag_sol.iter().zip([3.0, 3.0, 2.0].iter()) {
            assert!((got - exp).abs() <= 1e-14, "got {got}, expected {exp}");
        }
        let tr_diag =
            banded_spd_trace_ainv_b(&diag_factor, &[&[1.0, 2.0, 4.0], &[9.0, 9.0]]).unwrap();
        assert!((tr_diag - (0.5 + 0.5 + 0.5)).abs() <= 1e-14);

        let one = BandedCholesky::factor(&[&[9.0]]).unwrap();
        assert_eq!(one.solve(&[18.0]).unwrap(), vec![2.0]);
        assert!((one.log_det() - 9.0_f64.ln()).abs() <= 1e-14);
        assert!((banded_spd_trace_ainv_b(&one, &[&[3.0]]).unwrap() - (1.0 / 3.0)).abs() <= 1e-14);
    }

    #[test]
    fn takahashi_validates_before_growth_and_reuses_workspace_after_overflow() {
        let factor = BandedCholesky::factor(&[&[0.25, 0.25]]).unwrap();
        let mut ws = Workspace::new();
        assert!(matches!(
            banded_spd_trace_ainv_b_with_workspace(&factor, &[&[1.0]], &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            banded_spd_trace_ainv_b_with_workspace(
                &factor,
                &[&[1.0, 1.0], &[f64::INFINITY]],
                &mut ws
            ),
            Err(Error::NonFiniteInput { index: 0, .. })
        ));
        assert_eq!(ws.capacity_bytes(), 0);
        assert!(matches!(
            banded_spd_trace_ainv_b_with_workspace(&factor, &[&[f64::MAX, 1.0]], &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(
            banded_spd_trace_ainv_b_with_workspace(&factor, &[&[1.0, 2.0]], &mut ws).unwrap(),
            12.0
        );
    }

    #[test]
    fn banded_rejects_non_spd_and_invalid_shapes() {
        // Non-SPD pivot at index 1: [[1, 2], [2, 1]] -> Schur complement 1 - 4 = -3
        assert!(matches!(
            BandedCholesky::factor(&[&[1.0, 1.0], &[2.0]]),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));
        // Empty lower_bands or n == 0
        assert!(matches!(
            BandedCholesky::factor(&[]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            BandedCholesky::factor(&[&[]]),
            Err(Error::InvalidInput { .. })
        ));
        // Bandwidth >= n
        assert!(matches!(
            BandedCholesky::factor(&[&[2.0, 2.0], &[0.5], &[]]),
            Err(Error::InvalidInput { .. })
        ));
        // Bad subdiagonal length
        assert!(matches!(
            BandedCholesky::factor(&[&[2.0, 2.0, 2.0], &[0.5]]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        // Non-finite band entry
        assert!(matches!(
            BandedCholesky::factor(&[&[2.0, 2.0], &[f64::NAN]]),
            Err(Error::NonFiniteInput { index: 0, .. })
        ));
        // RHS length mismatch
        assert!(matches!(
            solve_banded_spd(&[&[2.0, 2.0], &[0.5]], &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        // Takahashi B dimension mismatch
        let f = BandedCholesky::factor(&[&[2.0, 2.0], &[0.5]]).unwrap();
        assert!(matches!(
            banded_spd_trace_ainv_b(&f, &[&[1.0, 1.0, 1.0]]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
    }

    #[test]
    fn ordinary_factor_handles_extreme_rhs_components() {
        let beta = 7.0 * 2.0_f64.powi(1021);
        let f = BandedCholesky::factor(&[&[4., 5.], &[-2.]]).unwrap();
        assert!(!f.scale.is_active());
        assert_eq!(
            f.solve(&[beta, beta]).unwrap(),
            [beta / 16. * 7., beta / 16. * 6.]
        );
        let q = f64::from_bits(1);
        for bands in [&[4.][..], &[4., 1.][..]] {
            let f = BandedCholesky::factor(&[bands]).unwrap();
            assert!(matches!(
                f.solve(&[q, 1.][..bands.len()]),
                Err(Error::NumericalInstability { .. })
            ));
        }
        let weak = BandedCholesky::factor(&[&[1., 1.], &[q]]).unwrap();
        assert!(matches!(
            weak.solve(&[0.25, 0.]),
            Err(Error::NumericalInstability { .. })
        ));
        let tiny = BandedCholesky::factor(&[&[q]]).unwrap();
        assert_eq!(tiny.solve(&[q]).unwrap(), [1.]);
        assert_eq!(banded_spd_trace_ainv_b(&tiny, &[&[q]]).unwrap(), 1.);
        assert!(matches!(
            banded_spd_trace_ainv_b(&tiny, &[&[1.]]),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn binary_congruence_recovers_factor_solution_and_indefinite_trace() {
        // A = S [[4,-2],[-2,5]] S and B = S [[1,3],[3,-1]] S.
        for (i, j) in [(400, -400), (-400, 400), (400, 400), (-400, -400)] {
            let (u, v) = (2.0_f64.powi(i), 2.0_f64.powi(j));
            for padded in [false, true] {
                let width = if padded { 2 } else { 1 };
                let a = [4. * u * u, 5. * v * v];
                let sub = [-2. * u * v, f64::NAN];
                let f = BandedCholesky::factor(&[&a, &sub[..width]]).unwrap();
                assert_eq!(f.factor_entry(0, 0), 2. * u);
                assert_eq!(f.factor_entry(1, 0), -v);
                assert_eq!(f.factor_entry(1, 1), 2. * v);
                assert_eq!(f.solve(&[u, v]).unwrap(), [(7. / 16.) / u, (6. / 16.) / v]);
                let expected = f64::from(4 + 2 * (i + j)) * core::f64::consts::LN_2;
                assert!((f.log_det() - expected).abs() < 5e-13);
                let trace = banded_spd_trace_ainv_b(
                    &f,
                    &[&[u * u, -v * v], &[3. * u * v, f64::NAN][..width]],
                )
                .unwrap();
                assert_eq!(trace, 13. / 16.);
            }
        }
    }

    #[test]
    fn pentadiagonal_fused_solve_trace_and_fallback_share_buffers() {
        // 64 A^-1 has diagonal [21,20,16], first band [6,8], second [-4].
        let d = [4., 5., 6.];
        let e = [-2., -3., f64::INFINITY];
        let f = [2., f64::NAN, f64::NEG_INFINITY];
        let factor = BandedCholesky::factor(&[&d, &e, &f]).unwrap();
        assert!(factor.penta);
        let mut out = [7.; 3];
        factor.solve_into(&[1., 2., -1.], &mut out).unwrap();
        assert_eq!(out, [37. / 64., 38. / 64., -4. / 64.]);
        assert!(matches!(
            factor.solve_into(&[f64::MAX, f64::NAN, f64::INFINITY], &mut out),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(out, [37. / 64., 38. / 64., -4. / 64.]);
        let mut ws = Workspace::new();
        let b: [&[f64]; 3] = [&[3., 1., -1.], &[1., 2., f64::NAN], &[-0.5]];
        let trace = banded_spd_trace_ainv_b_with_workspace(&factor, &b, &mut ws).unwrap();
        assert_eq!(trace, 115. / 64.);
        let capacity = ws.capacity_bytes();
        let large = 2.0_f64.powi(80);
        let cancelling = [large, 1., -(21. / 16.) * large];
        assert_eq!(
            banded_spd_trace_ainv_b_with_workspace(&factor, &[&cancelling], &mut ws).unwrap(),
            20. / 64.
        );
        assert_eq!(ws.capacity_bytes(), capacity);
        assert!(matches!(
            banded_spd_trace_ainv_b_with_workspace(&factor, &[&d, &e, &[f64::NAN]], &mut ws),
            Err(Error::NonFiniteInput { index: 0, .. })
        ));
    }

    #[test]
    fn pentadiagonal_scale_and_underflow_guards() {
        let tiny = f64::from_bits(1);
        let factor = BandedCholesky::factor(&[&[4.; 3], &[-0.; 2], &[0.]]).unwrap();
        assert!(matches!(
            factor.solve(&[tiny, 1., 1.]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            banded_spd_trace_ainv_b(&factor, &[&[tiny, 0., 0.]]),
            Err(Error::NumericalInstability { .. })
        ));
        let weak = BandedCholesky::factor(&[&[1.; 3], &[tiny, 0.], &[0.]]).unwrap();
        assert!(matches!(
            weak.solve(&[0.25, 0., 1.]),
            Err(Error::NumericalInstability { .. })
        ));
        let large = 2.0_f64.powi(400);
        let small = 1.0 / large;
        let d = [4. * large * large, 5. * small * small, 6. * large * large];
        let f = [2. * large * large];
        let scaled = BandedCholesky::factor(&[&d, &[-2., -3.], &f]).unwrap();
        let sol = scaled.solve(&[large, 2. * small, -large]).unwrap();
        assert_eq!(
            sol,
            [37. / 64. * small, 38. / 64. * large, -4. / 64. * small]
        );
        assert_eq!(
            banded_spd_trace_ainv_b(&scaled, &[&d, &[-2., -3.], &f]).unwrap(),
            3.
        );
    }

    #[test]
    fn pentadiagonal_growth_and_zero_cofactor_retry_checked_updates() {
        // R has n-1 rows with stencil [3,-6,2] truncated at the right edge.
        // det(R^T R + h e_n e_n^T) = 9^(n-1) h.
        const N: usize = 21;
        let mut d = [49.0; N];
        d[0] = 9.0;
        d[1] = 45.0;
        let mut e = [-30.0; N - 1];
        e[0] = -18.0;
        let f = [6.0; N - 2];
        for last in [40.0_f64.next_down(), 40.0] {
            d[N - 1] = last;
            let result = BandedCholesky::factor(&[&d, &e, &f]);
            assert!(matches!(
                result,
                Err(Error::NotPositiveDefinite { pivot_index, .. }) if pivot_index == N - 1
            ));
        }
        d[N - 1] = 40.0_f64.next_up();
        let factor = BandedCholesky::factor(&[&d, &e, &f]).unwrap();
        assert_eq!(factor.factor_entry(N - 1, N - 1), (d[N - 1] - 40.0).sqrt());

        // The inverse entry (2,0) vanishes since 2*2 - 4*1 = 0.
        let factor = BandedCholesky::factor(&[&[2., 4., 5.], &[2., 2.], &[1.]]).unwrap();
        let weight = 2.0_f64.powi(400);
        assert_eq!(
            banded_spd_trace_ainv_b(&factor, &[&[0.; 3], &[0.; 2], &[weight]]).unwrap(),
            0.0
        );
    }

    #[test]
    fn delicate_second_pivot_uses_exact_minor_sign() {
        let eps = f64::EPSILON;
        let x = 1. + eps;
        let y = 1. + 2.0_f64.powi(-25) + 2. * eps;
        let z = 1. + 2.0_f64.powi(-26) + eps;
        for e in [-800, 0, 800] {
            let s = 2.0_f64.powi(e);
            let f = BandedCholesky::factor(&[&[x * s, y / s], &[z]]).unwrap();
            assert!((f.factor_entry(1, 1) * s.sqrt() / eps - 1.).abs() <= 2. * eps);
            for n in [2, 3] {
                let d = 2. * s;
                assert!(matches!(
                    BandedCholesky::factor(&[&[d; 3][..n], &[d, 0.][..n - 1]]),
                    Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
                ));
            }
            assert!(matches!(
                BandedCholesky::factor(&[&[s, (1. + 2. * eps) / s], &[x]]),
                Err(Error::NotPositiveDefinite { .. })
            ));
        }
    }

    #[test]
    fn takahashi_trace_handles_tiny_off_diagonal_without_spurious_underflow() {
        let factor = BandedCholesky::factor(&[&[1.0, 1.0], &[1e-200]]).unwrap();
        let tr = banded_spd_trace_ainv_b(&factor, &[&[1.0, 1.0]]).unwrap();
        assert!((tr - 2.0).abs() <= 1e-15, "expected 2.0, got {tr:.16e}");
    }
}
