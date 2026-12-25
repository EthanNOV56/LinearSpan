//! Up-looking simplicial sparse Cholesky factorization ($P D A D P^\top = L L^\top$) with
//! Approximate Minimum Degree (AMD) fill-reducing ordering, reusable 3-phase symbolic/numeric
//! refactorization, blocked multi-RHS solves, general sparse Takahashi selected inversion, and
//! exact power-of-two scaling.
//!
//! # Triangle Convention
//!
//! [`SymbolicSparseCholesky::analyze`], [`SparseCholesky::factor`], [`SparseCholesky::factor_view`],
//! [`SparseCholesky::factor_with_symbolic`], [`SparseCholesky::refactor_into`],
//! [`sparse_spd_trace_ainv_b`], and [`CscMat::solve_spd_cholesky`] read **strictly the lower
//! triangle (`row >= col`)** of the input CSC matrix, ignoring any entries in the strict upper
//! triangle (`row < col`).
//! Consequently:
//! - Full symmetric CSC matrices and lower-triangular CSC matrices produce bitwise
//!   identical factorizations, log-determinants, selected inverses, and solutions.
//! - If only the diagonal and upper triangle are stored, the solver factors a diagonal
//!   matrix. A missing or nonpositive diagonal entry yields [`Error::NotPositiveDefinite`].

mod selinv;
mod solve_mat;
mod supernodal;
mod symbolic;

pub use selinv::{SparseSelInv, sparse_spd_trace_ainv_b, sparse_spd_trace_ainv_b_with_workspace};
use symbolic::SymbolicInner;
pub use symbolic::SymbolicSparseCholesky;

use crate::csc::{CscMat, CscView};
use crate::equilibration::{
    SCALE_EXP_THRESHOLD, checked_scale, checked_solution, common_shift, needs_scaling,
};
use crate::{filled_vec, neumaier_add, reserve_len, validate_finite_slice};
use linearspan_blas::blas1::with_fma;
use linearspan_core::minor::{CertifiedColumn, PivotProbe};
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{Error, Result, Workspace};

/// Reusable up-looking simplicial sparse Cholesky factorization $P D A D P^\top = L L^\top$.
///
/// Here $D$ is a diagonal power-of-two equilibration (identity for ordinary scales).
/// Each column of $L$ stores its positive diagonal first, followed by entries
/// in increasing row order. Values use CSC offsets. Columns in the same exact
/// supernode share suffixes of their row index lists in [`SymbolicSparseCholesky`].
///
/// Permutation convention matches [`crate::amd::AmdOrder`]:
/// `(P A P^T)_{k, m} = A_{perm[k], perm[m]}` and
/// `inv_perm[perm[k]] == k`.
#[derive(Debug, Clone)]
pub struct SparseCholesky {
    pub(crate) symbolic: SymbolicSparseCholesky,
    pub(crate) l_values: Vec<f64>,
    pub(crate) fused: bool,
    pub(crate) scaled: bool,
    pub(crate) scale_exps: Vec<i32>,
    pub(crate) log_det: f64,
    pub(crate) valid: bool,
    probes_buf: Vec<PivotProbe>,
    certified_buf: Vec<(usize, CertifiedColumn)>,
}

// Accumulate the pivot and growth probe together while each solved edge
// is live. The update order matches the topological reach.
struct PivotRow<'a> {
    diagonal: f64,
    probe: PivotProbe,
    previous: &'a [PivotProbe],
}

// In a panel, the first W-k entries of column k form the triangular diagonal block.
// The remaining rows are identical across columns. Stream these indices just once,
// keeping the block's unknowns in registers and leaving the CSC values in place.
pub(crate) struct Panel<'a, const W: usize> {
    pub(crate) cols: [&'a [f64]; W],
    pub(crate) rows: &'a [usize],
}

#[inline(always)]
pub(crate) fn subtract_product<const FUSED: bool>(acc: f64, a: f64, b: f64) -> f64 {
    if FUSED {
        (-a).mul_add(b, acc)
    } else {
        acc - a * b
    }
}

impl<const W: usize> Panel<'_, W> {
    #[inline(always)]
    pub(crate) fn tails(&self) -> [&[f64]; W] {
        let mut tails = self.cols;
        for (k, col) in tails.iter_mut().enumerate() {
            *col = &col[W - k..W - k + self.rows.len()];
        }
        tails
    }

    #[inline(always)]
    pub(crate) fn each_row(&self, mut apply: impl FnMut(usize, [f64; W])) {
        if W == 1 {
            // Singleton columns have no cross-column reuse. Unroll contiguous
            // index/value pairs instead, preserving the arithmetic order.
            let (rows, last_rows) = self.rows.as_chunks::<4>();
            let (values, last_values) = self.cols[0][1..].as_chunks::<4>();
            for (indices, vals) in rows.iter().zip(values) {
                for i in 0..4 {
                    apply(indices[i], [vals[i]; W]);
                }
            }
            for (&row, &value) in last_rows.iter().zip(last_values) {
                apply(row, [value; W]);
            }
        } else {
            let tails = self.tails();
            let (row_chunks, rem_rows) = self.rows.as_chunks::<4>();
            for (chunk_idx, indices) in row_chunks.iter().enumerate() {
                let base = chunk_idx * 4;
                for u in 0..4 {
                    apply(indices[u], std::array::from_fn(|k| tails[k][base + u]));
                }
            }
            let rem_base = row_chunks.len() * 4;
            for (u, &row) in rem_rows.iter().enumerate() {
                apply(row, std::array::from_fn(|k| tails[k][rem_base + u]));
            }
        }
    }

    #[inline(always)]
    fn forward<const FUSED: bool>(&self, x: &mut [f64], j: usize) -> Result<[f64; W]> {
        let mut y = [0.0; W];
        y.copy_from_slice(&x[j..j + W]);
        for k in 0..W {
            let quotient = y[k] / self.cols[k][0];
            if FUSED && quotient == 0.0 && y[k] != 0.0 {
                return Err(Error::NumericalInstability {
                    detail: "sparse triangular division underflowed".to_owned(),
                });
            }
            y[k] = quotient;
            for m in k + 1..W {
                y[m] = subtract_product::<FUSED>(y[m], self.cols[k][m - k], y[k]);
            }
        }
        // Sorted distinct endpoints prove a contiguous destination. The
        // vectorizable loop keeps the original update order within each row.
        if W >= 2
            && self.rows.len() >= 8
            && self.rows[self.rows.len() - 1] - self.rows[0] + 1 == self.rows.len()
        {
            let dest = &mut x[self.rows[0]..self.rows[0] + self.rows.len()];
            let tails = self.tails();
            for (i, dst) in dest.iter_mut().enumerate() {
                let mut acc = *dst;
                for k in 0..W {
                    acc = subtract_product::<FUSED>(acc, tails[k][i], y[k]);
                }
                *dst = acc;
            }
            return Ok(y);
        }
        self.each_row(
            #[inline(always)]
            |row, values| {
                let mut acc = x[row];
                for k in 0..W {
                    acc = subtract_product::<FUSED>(acc, values[k], y[k]);
                }
                x[row] = acc;
            },
        );
        Ok(y)
    }

    #[inline(always)]
    fn backward<const FUSED: bool>(&self, x: &mut [f64], j: usize) -> Result<()> {
        // Gather once per shared row and accumulate W independent dot products
        // before solving the transposed diagonal block.
        let mut y = [0.0; W];
        y.copy_from_slice(&x[j..j + W]);
        self.each_row(
            #[inline(always)]
            |row, values| {
                for k in 0..W {
                    y[k] = subtract_product::<FUSED>(y[k], values[k], x[row]);
                }
            },
        );
        for k in (0..W).rev() {
            for m in k + 1..W {
                y[k] = subtract_product::<FUSED>(y[k], self.cols[k][m - k], y[m]);
            }
            let quotient = y[k] / self.cols[k][0];
            if FUSED && quotient == 0.0 && y[k] != 0.0 {
                return Err(Error::NumericalInstability {
                    detail: "sparse triangular division underflowed".to_owned(),
                });
            }
            y[k] = quotient;
            x[j + k] = y[k];
        }
        Ok(())
    }
}

impl SparseCholesky {
    #[inline(always)]
    pub(crate) fn ensure_valid(&self) -> Result<()> {
        if !self.valid {
            return Err(Error::InvalidInput {
                detail: "SparseCholesky factor was invalidated by a failed refactor_into"
                    .to_owned(),
            });
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn exp_at(&self, orig: usize) -> i32 {
        if self.scaled {
            self.scale_exps.get(orig).copied().unwrap_or(0)
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn rhs_shift_for(&self, b: &[f64]) -> Result<i32> {
        common_shift(b.iter().enumerate().map(|(i, &v)| (v, self.exp_at(i))))
    }

    #[inline(always)]
    pub(crate) fn rows(&self, j: usize, end: usize) -> &[usize] {
        let sym = &*self.symbolic.inner;
        let start = sym.row_starts[j];
        &sym.l_row_idx[start..start + (end - sym.l_col_ptr[j])]
    }

    #[inline(always)]
    pub(crate) fn col_rows(&self, j: usize) -> &[usize] {
        let sym = &*self.symbolic.inner;
        let start = sym.row_starts[j];
        let len = sym.l_col_ptr[j + 1] - sym.l_col_ptr[j];
        &sym.l_row_idx[start..start + len]
    }

    // During factorization only the prefix ending at `end` in the first column
    // has been written. Every column in the panel has the same written tail.
    #[inline(always)]
    pub(crate) fn panel<const W: usize>(&self, j: usize, end: usize) -> Panel<'_, W> {
        let sym = &*self.symbolic.inner;
        let rows = &self.rows(j, end)[W..];
        let mut cols = [&[][..]; W];
        let starts = &sym.l_col_ptr[j..j + W];
        for (k, &start) in starts.iter().enumerate() {
            cols[k] = &self.l_values[start..start + (W - k) + rows.len()];
        }
        Panel { cols, rows }
    }

    /// Factorize a symmetric positive definite owned [`CscMat`] as $P D A D P^\top = L L^\top$.
    ///
    /// Only the lower triangle (`row >= col`) of `a` is accessed, so both full symmetric
    /// and lower-triangular CSC representations are accepted identically.
    ///
    /// # Errors
    ///
    /// Propagates all errors from [`SparseCholesky::factor_view`].
    #[inline]
    pub fn factor(a: &CscMat) -> Result<Self> {
        Self::factor_view(a.as_view())
    }

    /// Factorize a symmetric positive definite [`CscView`] as $P D A D P^\top = L L^\top$.
    ///
    /// Only the lower triangle (`row >= col`) of `a` is accessed, so both full symmetric
    /// and lower-triangular CSC representations produce identical factorizations.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a` is not square,
    /// - [`Error::NonFiniteInput`] if `a` contains `NaN` or infinite values,
    /// - [`Error::NotPositiveDefinite`] if any diagonal entry is missing (`0.0`) or `<= 0.0`,
    ///   or if a non-positive pivot is encountered during elimination, or
    /// - [`Error::NumericalInstability`] if symbolic nonzero counts or intermediate arithmetic
    ///   overflow, or the bounded minor check cannot resolve a suspect pivot.
    pub fn factor_view(a: CscView<'_, f64>) -> Result<Self> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky matrix must be square".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }

        // Fast upfront O(n) positive-diagonal gate before running AMD ordering.
        let col_ptr = a.col_ptr();
        let row_idx = a.row_idx();
        let values = a.values();
        for col in 0..n {
            let rows = &row_idx[col_ptr[col]..col_ptr[col + 1]];
            let off = if rows.first() == Some(&col) {
                0
            } else {
                rows.partition_point(|&r| r < col)
            };
            let diag = if rows.get(off) == Some(&col) {
                values[col_ptr[col] + off]
            } else {
                0.0
            };
            if !diag.is_finite() || diag <= 0.0 {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: col,
                    pivot_value: diag,
                });
            }
        }

        let sym = SymbolicSparseCholesky::analyze(a)?;
        let mut ws = Workspace::new();
        Self::factor_with_symbolic_inner(&sym, a, &mut ws, true)
    }

    /// Factorize a symmetric positive definite [`CscView`] reusing a precomputed
    /// [`SymbolicSparseCholesky`] structure and scratch [`Workspace`].
    ///
    /// Produces `0`-ULP bitwise identical factor values, equilibration exponents, and
    /// `log_det()` to [`Self::factor_view`] on the same matrix while skipping AMD ordering,
    /// elimination-tree construction, and symbolic row-index assembly.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a` dimensions do not match `symbolic.len()`,
    /// - [`Error::InvalidInput`] if the lower-triangle (`row >= col`) sparsity pattern of `a`
    ///   differs from `symbolic`,
    /// - [`Error::NotPositiveDefinite`] if any diagonal or Schur-complement pivot is `<= 0.0`,
    /// - [`Error::AllocationFailed`] if factor or workspace allocation fails, or
    /// - [`Error::NumericalInstability`] if equilibration or pivot certification fails.
    pub fn factor_with_symbolic(
        symbolic: &SymbolicSparseCholesky,
        a: CscView<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<Self> {
        Self::factor_with_symbolic_inner(symbolic, a, ws, false)
    }

    fn factor_with_symbolic_inner(
        symbolic: &SymbolicSparseCholesky,
        a: CscView<'_, f64>,
        ws: &mut Workspace,
        pattern_prechecked: bool,
    ) -> Result<Self> {
        let n = symbolic.len();
        if a.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky matrix row count".to_owned(),
                expected: n,
                actual: a.nrows(),
            });
        }
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky matrix must be square".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        let mut chol = Self {
            symbolic: symbolic.clone(),
            l_values: filled_vec(symbolic.nnz_l(), 0.0)?,
            fused: false,
            scaled: false,
            scale_exps: filled_vec(n, 0_i32)?,
            log_det: 0.0,
            valid: false,
            probes_buf: filled_vec(n, PivotProbe::default())?,
            certified_buf: Vec::new(),
        };
        chol.refactor_into_inner(a, ws, pattern_prechecked)?;
        Ok(chol)
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation [`Self::refactor_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the workspace byte sum overflows `isize::MAX`.
    #[inline]
    pub fn refactor_workspace_bytes(&self) -> Result<usize> {
        self.symbolic.factor_workspace_bytes()
    }

    /// Borrow the immutable [`SymbolicSparseCholesky`] structure associated with this factor.
    #[inline]
    #[must_use]
    pub fn symbolic(&self) -> &SymbolicSparseCholesky {
        &self.symbolic
    }

    /// Refactorize a new numeric [`CscView`] in place with the same lower-triangle (`row >= col`)
    /// sparsity pattern, performing **strictly zero heap allocations** once `ws` holds at least
    /// [`Self::refactor_workspace_bytes`] bytes.
    ///
    /// Matches fresh [`Self::factor_view`] to `0` ULP on identical CSC values. All dimension,
    /// lower-triangle sparsity-pattern, diagonal-positivity, and input-scaling checks run before
    /// modifying `self`, so any upfront validation error leaves the previous factor completely
    /// intact. If an indefinite Schur-complement pivot fails mid-elimination, `self` fails closed
    /// on subsequent solves until a valid `refactor_into` succeeds.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a` dimensions do not match `self.len()`,
    /// - [`Error::InvalidInput`] if the lower-triangle (`row >= col`) sparsity pattern of `a`
    ///   differs from `self.symbolic()`,
    /// - [`Error::NotPositiveDefinite`] if any diagonal entry is missing/`<= 0.0` or an
    ///   elimination pivot is `<= 0.0`,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if scaling or arithmetic overflows/underflows.
    pub fn refactor_into(&mut self, a: CscView<'_, f64>, ws: &mut Workspace) -> Result<()> {
        self.refactor_into_inner(a, ws, false)
    }

    fn refactor_into_inner(
        &mut self,
        a: CscView<'_, f64>,
        ws: &mut Workspace,
        pattern_prechecked: bool,
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        if a.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky refactor_into matrix row count".to_owned(),
                expected: n,
                actual: a.nrows(),
            });
        }
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky refactor_into matrix column count".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }

        let col_ptr = a.col_ptr();
        let row_idx = a.row_idx();
        let values = a.values();

        // Phase 1: Validate lower-triangle (`row >= col`) pattern match and positive diagonals
        // before mutating `self` or `ws`.
        let mut extreme = false;
        {
            let sym = &*self.symbolic.inner;
            for col in 0..n {
                let start = col_ptr[col];
                let end = col_ptr[col + 1];
                let rows = &row_idx[start..end];
                let off = if rows.first() == Some(&col) {
                    0
                } else {
                    rows.partition_point(|&r| r < col)
                };
                let got_lower = &rows[off..];
                if !pattern_prechecked {
                    let exp_lower =
                        &sym.lower_row_idx[sym.lower_col_ptr[col]..sym.lower_col_ptr[col + 1]];
                    if got_lower != exp_lower {
                        return Err(Error::InvalidInput {
                            detail: format!(
                                "SparseCholesky refactor_into lower-triangle sparsity pattern mismatch at column {col}"
                            ),
                        });
                    }
                }
                let diag = if got_lower.first() == Some(&col) {
                    values[start + off]
                } else {
                    0.0
                };
                if !diag.is_finite() || diag <= 0.0 {
                    return Err(Error::NotPositiveDefinite {
                        pivot_index: col,
                        pivot_value: diag,
                    });
                }
                extreme |= pow2_exponent(diag).abs() > SCALE_EXP_THRESHOLD;
            }
        }

        let lower_nnz = self.symbolic.inner.lower_row_idx.len();
        let req = self.symbolic.factor_workspace_bytes()?;
        let frame = ws.try_scope(req)?;

        if self.symbolic.inner.supernodal.is_some() {
            let (n_super, max_front_elems, peak_l21_elems, max_contrib, max_height) = self
                .symbolic
                .inner
                .supernodal
                .as_ref()
                .map_or((0, 0, 0, 0, 0), |s| {
                    (
                        s.n_super,
                        s.max_front_elems,
                        s.peak_l21_elems,
                        s.max_contrib_elems,
                        s.max_front_height,
                    )
                });

            let (c_values, frame) = frame.try_alloc::<f64>(lower_nnz)?;
            let (orig_diag, frame) = frame.try_alloc::<f64>(n)?;
            let (front_buf, frame) = frame.try_alloc::<f64>(max_front_elems)?;
            let (l21_buf, frame) = frame.try_alloc::<f64>(peak_l21_elems)?;
            let (contrib_buf, frame) = frame.try_alloc::<f64>(max_contrib)?;
            let (row_map, frame) = frame.try_alloc::<u32>(n)?;
            let (rel_rows, frame) = frame.try_alloc::<u32>(max_height)?;
            let (desc_meta, frame) = frame.try_alloc::<u32>(n_super.saturating_mul(3))?;
            let (temp_exps, blas_frame) = frame.try_alloc::<u32>(n)?;

            // Phase 2 (supernodal): Compute optional binary equilibration and stage scaled entries
            // into `c_values` and `orig_diag` before mutating `self`.
            {
                let sym = &*self.symbolic.inner;
                if extreme {
                    for (col, slot) in temp_exps.iter_mut().enumerate() {
                        let start = col_ptr[col];
                        let rows = &row_idx[start..col_ptr[col + 1]];
                        let off = if rows.first() == Some(&col) {
                            0
                        } else {
                            rows.partition_point(|&r| r < col)
                        };
                        let d = values[start + off];
                        *slot = (-pow2_exponent(d).div_euclid(2)) as u32;
                    }
                }
                for orig_col in 0..n {
                    let start = col_ptr[orig_col];
                    let end = col_ptr[orig_col + 1];
                    let rows = &row_idx[start..end];
                    let off = if rows.first() == Some(&orig_col) {
                        0
                    } else {
                        rows.partition_point(|&r| r < orig_col)
                    };
                    let vals = &values[start + off..end];
                    let sym_base = sym.lower_col_ptr[orig_col];
                    let lower_rows = &sym.lower_row_idx[sym_base..sym.lower_col_ptr[orig_col + 1]];
                    let e_col = if extreme {
                        temp_exps[orig_col] as i32
                    } else {
                        0
                    };
                    let pcol = sym.inv_perm[orig_col];
                    for (idx, (&orig_row, &val)) in lower_rows.iter().zip(vals).enumerate() {
                        let scaled_val = if extreme {
                            checked_scale(val, (temp_exps[orig_row] as i32) + e_col)?
                        } else {
                            val
                        };
                        c_values[sym.c_map[sym_base + idx]] = scaled_val;
                        if orig_row == orig_col {
                            orig_diag[pcol] = scaled_val;
                        }
                    }
                }
            }

            // Phase 3 (supernodal): Commit scaling state and execute left-looking BLAS-3 supernodal
            // Cholesky with L2/L3-hot `front_buf`, compact multifrontal `l21_buf` stack, and
            // immediate per-supernode exact-CSC extraction into `self.l_values`.
            self.valid = false;
            self.fused = false;
            self.scaled = extreme;
            if extreme {
                for (dst, &src) in self.scale_exps.iter_mut().zip(temp_exps.iter()) {
                    *dst = src as i32;
                }
            }
            self.certified_buf.clear();

            let sym_arc = self.symbolic.inner.clone();
            let Some(ref sn) = sym_arc.supernodal else {
                return Err(Error::NumericalInstability {
                    detail: "missing supernodal symbolic metadata".to_owned(),
                });
            };

            let mut probes = std::mem::take(&mut self.probes_buf);
            let result = with_fma(
                #[inline(always)]
                || {
                    supernodal::factor_supernodal(
                        &sym_arc,
                        sn,
                        &mut self.l_values,
                        &mut self.fused,
                        self.scaled,
                        &self.scale_exps,
                        &mut probes,
                        c_values,
                        orig_diag,
                        front_buf,
                        l21_buf,
                        contrib_buf,
                        row_map,
                        rel_rows,
                        desc_meta,
                        blas_frame,
                    )
                },
            );
            self.probes_buf = probes;
            return match result {
                Ok(log_det) => {
                    self.log_det = log_det;
                    self.valid = true;
                    Ok(())
                }
                Err(err) => {
                    self.log_det = f64::NAN;
                    Err(err)
                }
            };
        }

        let (c_values, frame) = frame.try_alloc::<f64>(lower_nnz)?;
        let (x, frame) = frame.try_alloc_zeroed::<f64>(n)?;
        let (col_write, frame) = frame.try_alloc::<usize>(n)?;
        let (temp_exps, _) = frame.try_alloc::<u32>(n)?;

        // Phase 2: Compute optional binary diagonal equilibration and scatter scaled lower-triangle
        // entries into `c_values` before mutating `self`.
        {
            let sym = &*self.symbolic.inner;
            if extreme {
                for (col, slot) in temp_exps.iter_mut().enumerate() {
                    let start = col_ptr[col];
                    let rows = &row_idx[start..col_ptr[col + 1]];
                    let off = if rows.first() == Some(&col) {
                        0
                    } else {
                        rows.partition_point(|&r| r < col)
                    };
                    let d = values[start + off];
                    *slot = (-pow2_exponent(d).div_euclid(2)) as u32;
                }
            }

            for orig_col in 0..n {
                let start = col_ptr[orig_col];
                let end = col_ptr[orig_col + 1];
                let rows = &row_idx[start..end];
                let off = if rows.first() == Some(&orig_col) {
                    0
                } else {
                    rows.partition_point(|&r| r < orig_col)
                };
                let vals = &values[start + off..end];
                let sym_base = sym.lower_col_ptr[orig_col];
                let lower_rows = &sym.lower_row_idx[sym_base..sym.lower_col_ptr[orig_col + 1]];
                let e_col = if extreme {
                    temp_exps[orig_col] as i32
                } else {
                    0
                };
                for (idx, (&orig_row, &val)) in lower_rows.iter().zip(vals).enumerate() {
                    let scaled_val = if extreme {
                        checked_scale(val, (temp_exps[orig_row] as i32) + e_col)?
                    } else {
                        val
                    };
                    c_values[sym.c_map[sym_base + idx]] = scaled_val;
                }
            }
        }

        // Phase 3: Commit scaling state and execute up-looking numeric Cholesky in place.
        self.valid = false;
        self.fused = false;
        self.scaled = extreme;
        if extreme {
            for (dst, &src) in self.scale_exps.iter_mut().zip(temp_exps.iter()) {
                *dst = src as i32;
            }
        }
        self.probes_buf.fill(PivotProbe::default());
        self.certified_buf.clear();

        let mut probes = std::mem::take(&mut self.probes_buf);
        let mut certified = std::mem::take(&mut self.certified_buf);
        let sym_arc = self.symbolic.inner.clone();

        let result = with_fma(
            #[inline(always)]
            || {
                Self::factor_numeric_kernel(
                    &sym_arc,
                    &mut self.l_values,
                    &mut self.fused,
                    self.scaled,
                    &self.scale_exps,
                    &mut probes,
                    &mut certified,
                    c_values,
                    x,
                    col_write,
                )
            },
        );
        self.probes_buf = probes;
        self.certified_buf = certified;
        match result {
            Ok(log_det) => {
                self.log_det = log_det;
                self.valid = true;
                Ok(())
            }
            Err(err) => {
                self.log_det = f64::NAN;
                Err(err)
            }
        }
    }

    #[inline(always)]
    fn eliminate_slice<const W: usize, const FUSED: bool>(
        sym: &SymbolicInner,
        l_values: &mut [f64],
        j: usize,
        k: usize,
        col_write: &mut [usize],
        x: &mut [f64],
        row: &mut PivotRow<'_>,
    ) -> Result<()> {
        let cols = &mut col_write[j..j + W];
        let end = cols[0];
        let r_start = sym.row_starts[j];
        let rows = &sym.l_row_idx[r_start + W..r_start + (end - sym.l_col_ptr[j])];
        let mut panel_cols = [&[][..]; W];
        for (idx, &start) in sym.l_col_ptr[j..j + W].iter().enumerate() {
            panel_cols[idx] = &l_values[start..start + (W - idx) + rows.len()];
        }
        let solved = (Panel {
            cols: panel_cols,
            rows,
        })
        .forward::<FUSED>(x, j)?;
        let previous = &row.previous[j..j + W];
        x[j..j + W].fill(0.0);
        for (offset, l_kj) in solved.into_iter().enumerate() {
            let col = j + offset;
            if !l_kj.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "non-finite off-diagonal Cholesky factor entry at ({k}, {col})"
                    ),
                });
            }
            row.diagonal = (-l_kj).mul_add(l_kj, row.diagonal);
            l_values[cols[offset]] = l_kj;
            cols[offset] += 1;
            row.probe.add(l_kj, previous[offset]);
        }
        Ok(())
    }

    // Keep mul_add on the diagonal updates and certified retries even
    // when the runtime dispatch selects the scalar implementation.
    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        reason = "inlined numeric kernel borrows disjoint factor and workspace buffers directly inside run_fma"
    )]
    fn factor_numeric_kernel(
        sym: &SymbolicInner,
        l_values: &mut [f64],
        fused: &mut bool,
        scaled: bool,
        scale_exps: &[i32],
        probes: &mut [PivotProbe],
        certified: &mut Vec<(usize, CertifiedColumn)>,
        c_values: &[f64],
        x: &mut [f64],
        col_write: &mut [usize],
    ) -> Result<f64> {
        let n = sym.n;
        col_write.copy_from_slice(&sym.l_col_ptr[..n]);

        let mut sum_ln_diag = 0.0_f64;
        let mut comp_ln_diag = 0.0_f64;

        // Permutation scatters C into unsorted columns. Only the cold
        // verification path needs random access to these original entries.
        let get = |i: usize, j: usize| {
            (sym.c_col_ptr[i]..sym.c_col_ptr[i + 1])
                .find(|&pos| sym.c_row_idx[pos] == j)
                .map_or(0.0, |pos| c_values[pos])
        };

        let relative_roundoff = n.max(4) as f64 * f64::EPSILON;
        let mut k = 0_usize;
        while k < n {
            let mut d = 0.0_f64;
            for pos in sym.c_col_ptr[k]..sym.c_col_ptr[k + 1] {
                let i = sym.c_row_idx[pos];
                let val = c_values[pos];
                if i == k {
                    d = val;
                } else {
                    x[i] = val;
                }
            }

            // Up-looking sparse triangular solve `L_{0..k, 0..k} l_k = C_{0..k, k}` over the
            // precomputed topological panel schedule `row_panels[row_panel_ptr[k]..row_panel_ptr[k+1]]`.
            let diagonal_k = d;
            let roundoff = relative_roundoff * diagonal_k;
            let mut row = PivotRow {
                diagonal: d,
                probe: PivotProbe::default(),
                previous: probes,
            };
            let tokens = &sym.row_panels[sym.row_panel_ptr[k]..sym.row_panel_ptr[k + 1]];
            if !*fused {
                for &tok in tokens {
                    let j = tok >> 2;
                    match tok & 3 {
                        3 => Self::eliminate_slice::<4, false>(
                            sym, l_values, j, k, col_write, x, &mut row,
                        ),
                        2 => Self::eliminate_slice::<3, false>(
                            sym, l_values, j, k, col_write, x, &mut row,
                        ),
                        1 => Self::eliminate_slice::<2, false>(
                            sym, l_values, j, k, col_write, x, &mut row,
                        ),
                        _ => Self::eliminate_slice::<1, false>(
                            sym, l_values, j, k, col_write, x, &mut row,
                        ),
                    }?;
                }
            } else {
                for &tok in tokens {
                    let base_j = tok >> 2;
                    let used = (tok & 3) + 1;
                    for j in base_j..base_j + used {
                        if !certified.is_empty()
                            && let Ok(at) = certified.binary_search_by_key(&j, |&(col, _)| col)
                        {
                            let edge = certified[at].1.edge(k, get)?;
                            let pos = col_write[j];
                            let start_j = sym.l_col_ptr[j];
                            let r_start = sym.row_starts[j];
                            let len_j = pos - start_j;
                            let rows_j = &sym.l_row_idx[r_start + 1..r_start + len_j];
                            let vals_j = &l_values[start_j + 1..pos];
                            for (&r, &v) in rows_j.iter().zip(vals_j) {
                                x[r] = (-edge).mul_add(v, x[r]);
                            }
                            x[j] = 0.0;
                            row.diagonal = (-edge).mul_add(edge, row.diagonal);
                            l_values[pos] = edge;
                            col_write[j] += 1;
                            row.probe.add(edge, probes[j]);
                        } else {
                            Self::eliminate_slice::<1, true>(
                                sym, l_values, j, k, col_write, x, &mut row,
                            )?;
                        }
                    }
                }
            }

            let d = row.diagonal;
            let mut state = row.probe;
            let mut l_kk = if d > 0.0 { d.sqrt() } else { 0.0 };
            state.finish(diagonal_k, l_kk);
            if !*fused && d <= roundoff {
                *fused = true;
                col_write.copy_from_slice(&sym.l_col_ptr[..n]);
                x.fill(0.0);
                sum_ln_diag = 0.0;
                comp_ln_diag = 0.0;
                k = 0;
                continue;
            }

            if !d.is_finite() {
                if d.is_sign_negative() {
                    return Err(Error::NotPositiveDefinite {
                        pivot_index: k,
                        pivot_value: d,
                    });
                }
                return Err(Error::NumericalInstability {
                    detail: format!("Cholesky pivot overflowed or became NaN at step {k}"),
                });
            }
            if state.suspect() {
                let factor = |i: usize, j: usize| {
                    let start = sym.l_col_ptr[j];
                    let r_start = sym.row_starts[j];
                    let rows = &sym.l_row_idx[r_start..r_start + (col_write[j] - start)];
                    rows.binary_search(&i)
                        .map_or(0.0, |pos| l_values[start + pos])
                };
                if let Some(col) = state.verify(k, l_kk, get, factor).map_err(|err| {
                    if d < 0.0 && matches!(err, Error::NotPositiveDefinite { .. }) {
                        let exp_orig = if scaled {
                            scale_exps.get(sym.perm[k]).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        let unscaled = scale_by_pow2_exp(d, -2 * exp_orig);
                        Error::NotPositiveDefinite {
                            pivot_index: k,
                            pivot_value: if unscaled.is_finite() && unscaled < 0.0 {
                                unscaled
                            } else {
                                d
                            },
                        }
                    } else {
                        err
                    }
                })? {
                    if !*fused {
                        *fused = true;
                    }
                    l_kk = col.diagonal();
                    if col_write[k] + 1 < sym.l_col_ptr[k + 1] {
                        let len = certified.len() + 1;
                        reserve_len(certified, len)?;
                        certified.push((k, col));
                    }
                }
            }
            probes[k] = state;
            neumaier_add(&mut sum_ln_diag, &mut comp_ln_diag, l_kk.ln());

            let k_start = col_write[k];
            l_values[k_start] = l_kk;
            col_write[k] = k_start + 1;
            k += 1;
        }

        for (j, &written) in col_write.iter().enumerate() {
            if written != sym.l_col_ptr[j + 1] {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "symbolic/numeric Cholesky column count mismatch at column {j}: expected {}, wrote {}",
                        sym.l_col_ptr[j + 1] - sym.l_col_ptr[j],
                        written - sym.l_col_ptr[j]
                    ),
                });
            }
        }

        let scale_log_shift = if scaled {
            let sum: f64 = scale_exps.iter().map(|&e| f64::from(e)).sum();
            -2.0 * core::f64::consts::LN_2 * sum
        } else {
            0.0
        };
        Ok(2.0 * (sum_ln_diag + comp_ln_diag) + scale_log_shift)
    }

    /// Solve $A x = b$ using the precomputed sparse Cholesky factorization, returning $x$.
    ///
    /// # Errors
    ///
    /// Propagates all dimension, finiteness, and overflow errors from [`Self::solve_into`].
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        self.ensure_valid()?;
        let n = self.len();
        if b.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky right-hand side b".to_owned(),
                expected: n,
                actual: b.len(),
            });
        }
        validate_finite_slice(b, "b")?;
        let mut x = vec![0.0_f64; n];
        let mut work = vec![0.0_f64; n];
        self.solve_into(b, &mut x, &mut work)?;
        Ok(x)
    }

    /// Solve $A x = b$ via $x = D P^\top L^{-\top} L^{-1} P D b$ into `x` using caller-supplied
    /// scratch slice `work` (length `>= self.len()`), performing **strictly zero heap allocations**.
    ///
    /// `x` is left completely unmodified if any validation, numerical overflow, or
    /// unrepresentable underflow error occurs.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if this factor was invalidated by a failed [`Self::refactor_into`],
    /// - [`Error::DimensionMismatch`] if `b.len() != self.len()`, `x.len() != self.len()`,
    ///   or `work.len() < self.len()`,
    /// - [`Error::NonFiniteInput`] if `b` contains `NaN` or infinite values, or
    /// - [`Error::NumericalInstability`] on irreversible input scaling, overflow
    ///   or loss of a nonzero solution component on restoration.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64], work: &mut [f64]) -> Result<()> {
        self.ensure_valid()?;
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        if b.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky right-hand side b".to_owned(),
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky solution buffer x".to_owned(),
                expected: n,
                actual: x.len(),
            });
        }
        if work.len() < n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky scratch buffer work".to_owned(),
                expected: n,
                actual: work.len(),
            });
        }

        let extreme_rhs = with_fma(
            #[inline(always)]
            || needs_scaling(b),
        );
        if extreme_rhs {
            validate_finite_slice(b, "b")?;
        }
        if b.iter().all(|&v| v == 0.0) {
            x.fill(0.0);
            return Ok(());
        }
        let use_scaling = self.scaled || extreme_rhs;
        let shift = if use_scaling {
            self.rhs_shift_for(b)?
        } else {
            0
        };

        let w = &mut work[..n];

        let out_scale = if self.fused || use_scaling {
            self.substitute::<true>(b, w, shift)?
        } else {
            let magnitude = with_fma(
                #[inline(always)]
                || self.substitute::<false>(b, w, 0),
            )?;
            if magnitude.is_finite() && magnitude != 0.0 {
                magnitude
            } else {
                // A product may overflow before cancellation, even when the
                // fused result is representable. Retry from the original RHS.
                self.substitute::<true>(b, w, 0)?
            }
        };
        if !out_scale.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "SparseCholesky triangular solve produced non-finite value".to_owned(),
            });
        }

        // Restore in scratch before committing any output. The exponent
        // belongs to the original coordinate, not the permuted slot.
        if use_scaling {
            for (slot, &orig) in w.iter_mut().zip(&sym.perm) {
                *slot = checked_solution(*slot, self.exp_at(orig) - shift)?;
            }
        }

        if out_scale == 0.0 {
            return Err(Error::NumericalInstability {
                detail:
                    "SparseCholesky unscaled solution underflowed completely to zero for nonzero RHS"
                        .to_owned(),
            });
        }

        for (slot, &k) in x.iter_mut().zip(&sym.inv_perm) {
            *slot = w[k];
        }
        Ok(())
    }

    #[inline(always)]
    fn forward<const W: usize, const FUSED: bool>(&self, w: &mut [f64], j: usize) -> Result<()> {
        let end = self.symbolic.inner.l_col_ptr[j + 1];
        let y = self.panel::<W>(j, end).forward::<FUSED>(w, j)?;
        w[j..j + W].copy_from_slice(&y);
        Ok(())
    }

    #[inline(always)]
    fn backward<const W: usize, const FUSED: bool>(&self, w: &mut [f64], j: usize) -> Result<()> {
        let end = self.symbolic.inner.l_col_ptr[j + 1];
        self.panel::<W>(j, end).backward::<FUSED>(w, j)
    }

    #[inline(always)]
    pub(crate) fn substitute<const FUSED: bool>(
        &self,
        b: &[f64],
        w: &mut [f64],
        shift: i32,
    ) -> Result<f64> {
        let sym = &*self.symbolic.inner;
        if !FUSED || (shift == 0 && !self.scaled) {
            for (slot, &orig) in w.iter_mut().zip(&sym.perm) {
                *slot = b[orig];
            }
        } else {
            for (slot, &orig) in w.iter_mut().zip(&sym.perm) {
                *slot = scale_by_pow2_exp(b[orig], self.exp_at(orig) + shift);
            }
        }
        if FUSED {
            // Preserve column order (including in L^T) for sensitive systems.
            for j in 0..sym.n {
                self.forward::<1, true>(w, j)?;
            }
            for j in (0..sym.n).rev() {
                self.backward::<1, true>(w, j)?;
            }
        } else {
            for bounds in sym.panels.windows(2) {
                let j = bounds[0];
                match bounds[1] - j {
                    4 => self.forward::<4, false>(w, j),
                    3 => self.forward::<3, false>(w, j),
                    2 => self.forward::<2, false>(w, j),
                    _ => self.forward::<1, false>(w, j),
                }?;
            }
            for bounds in sym.panels.windows(2).rev() {
                let j = bounds[0];
                match bounds[1] - j {
                    4 => self.backward::<4, false>(w, j),
                    3 => self.backward::<3, false>(w, j),
                    2 => self.backward::<2, false>(w, j),
                    _ => self.backward::<1, false>(w, j),
                }?;
            }
        }
        Ok(magnitude_scale(w))
    }

    /// Natural logarithm of the determinant $\ln \det(A)$, adjusted for exact power-of-two
    /// matrix scaling so extreme-scale matrices ($10^{\pm 300}$) never overflow or underflow.
    #[inline]
    #[must_use]
    pub const fn log_det(&self) -> f64 {
        self.log_det
    }

    /// Total number of stored nonzeros in the lower-triangular Cholesky factor $L$
    /// (including the $n$ diagonal entries).
    #[inline]
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        self.l_values.len()
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.symbolic.inner.n
    }

    /// Returns `true` if `n == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.symbolic.inner.n == 0
    }

    /// Fill-reducing permutation of length `n` (`(P A P^T)_{k, m} = A_{perm[k], perm[m]}`).
    #[inline]
    #[must_use]
    pub fn perm(&self) -> &[usize] {
        &self.symbolic.inner.perm
    }

    /// Inverse permutation of length `n` (`inv_perm[perm[k]] == k`).
    #[inline]
    #[must_use]
    pub fn inv_perm(&self) -> &[usize] {
        &self.symbolic.inner.inv_perm
    }
}

// Only the largest binary exponent is needed for scaling. An all-ones
// exponent also catches both infinities and every NaN payload. Inspect the
// significands when all entries are subnormal or zero.
#[inline]
pub(crate) fn magnitude_scale(values: &[f64]) -> f64 {
    let exp = values
        .iter()
        .fold(0_u32, |max, x| max.max((x.abs().to_bits() >> 52) as u32));
    if exp == 0 {
        values.iter().fold(0.0_f64, |max, x| max.max(x.abs()))
    } else {
        f64::from_bits(u64::from(exp) << 52)
    }
}

#[cfg(test)]
mod tests {
    use super::{SparseCholesky, SymbolicSparseCholesky};
    use crate::amd::amd_order_csc;
    use crate::csc::{CscMat, CscView};
    use crate::spmv::spmv_csc;
    use linearspan_core::{Error, Workspace, l2_norm};

    #[test]
    fn dense_supernode_shares_indices_across_panel_splits() {
        let lower: Vec<_> = (0..20)
            .flat_map(|j| (j..20).map(move |i| (i, j, 1.0 + f64::from(i == j))))
            .collect();
        let a = CscMat::from_triplets(20, 20, &lower).unwrap();
        let f = SparseCholesky::factor(&a).unwrap();
        assert_eq!(f.symbolic.inner.l_row_idx, (0..20).collect::<Vec<_>>());
        assert_eq!(f.nnz_l(), 210);
        let x = f.solve(&[21.0; 20]).unwrap();
        assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-13));
    }

    #[test]
    fn scaled_gram_reconstructs_with_symbolic_fill_after_cancellation() {
        // Columns of X form K(2,4) in the Gram graph. Every diagonal of
        // X^T X + I is four or five, so equilibration must undo the input scaling and divide by two.
        // Each leaf uses three coordinates, two shared with the hubs.
        let mut x = [[0.0; 12]; 6];
        for (k, sign) in [1., -1., 1., -1.].into_iter().enumerate() {
            x[0][3 * k] = 1.;
            x[1][3 * k + 1] = sign;
            x[k + 2][3 * k..3 * k + 3].fill(1.);
        }
        let order = [0, 2, 1, 3, 4, 5];
        let shifts = [-400, 200, 400, 0, -250, 40];
        let gram = |i: usize, j: usize| {
            x[order[i]]
                .iter()
                .zip(x[order[j]])
                .map(|(u, v)| u * v)
                .sum::<f64>()
                + f64::from(i == j)
        };
        let mut entries = Vec::new();
        for i in 0..6 {
            for j in 0..=i {
                if gram(i, j) != 0.0 {
                    entries.push((i, j, gram(i, j) * 2.0_f64.powi(shifts[i] + shifts[j])));
                }
            }
        }
        let a = CscMat::from_triplets(6, 6, &entries).unwrap();
        let chol = SparseCholesky::factor(&a).unwrap();
        let amd = amd_order_csc(a.as_view()).unwrap();
        let p = chol.perm();
        assert_eq!(p, amd.perm());
        assert_ne!(p, chol.inv_perm());
        for (k, &orig) in p.iter().enumerate() {
            assert_eq!(chol.inv_perm()[orig], k);
            assert_eq!(chol.exp_at(orig), -shifts[orig] - 1);
        }

        // Eliminate by joining all remaining neighbors of each pivot.
        let mut graph = [[false; 6]; 6];
        for (i, row) in graph.iter_mut().enumerate() {
            for (j, edge) in row.iter_mut().enumerate() {
                *edge = gram(p[i], p[j]) != 0.0;
            }
        }
        let mut l = [[0.0; 6]; 6];
        let mut nnz = 0;
        for (k, col_ptr) in chol.symbolic.col_ptr().windows(2).enumerate() {
            let rows: Vec<_> = (k..6).filter(|&i| graph[k][i]).collect();
            let col = col_ptr[0]..col_ptr[1];
            assert_eq!(chol.rows(k, col.end), rows);
            nnz += rows.len();
            for (&i, &v) in rows.iter().zip(&chol.l_values[col]) {
                l[i][k] = v;
                for &j in &rows {
                    graph[i][j] = true;
                }
            }
        }
        assert_eq!(amd.estimated_lnz(), nnz);
        assert_eq!(chol.nnz_l(), nnz);
        // Opposite signed leaf updates cancel the fill between the hubs.
        let a = chol.inv_perm()[0];
        let b = chol.inv_perm()[2];
        assert!(graph[a][b]);
        assert_eq!(l[a.max(b)][a.min(b)], 0.0);
        for (i, row) in l.iter().enumerate() {
            for (j, other) in l.iter().enumerate() {
                let dot = row.iter().zip(other).map(|(u, v)| u * v).sum::<f64>();
                let want = gram(p[i], p[j]) / 4.0;
                assert!(
                    (dot - want).abs() <= 8.0 * f64::EPSILON,
                    "({i},{j}) {dot} vs {want}"
                );
            }
        }
    }

    /// Reference dense Cholesky factorization `A = L L^T` (row-major `n x n`) returning `(L, log_det)`.
    fn dense_cholesky_ref(a: &[f64], n: usize) -> (Vec<f64>, f64) {
        let mut l = vec![0.0_f64; n * n];
        let mut log_det = 0.0_f64;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                if i == j {
                    assert!(sum > 0.0, "reference dense matrix not SPD at {i}: {sum}");
                    let lii = sum.sqrt();
                    l[i * n + i] = lii;
                    log_det += 2.0 * lii.ln();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        (l, log_det)
    }

    fn dense_chol_solve_ref(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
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

    fn rel_l2_err(got: &[f64], expected: &[f64]) -> f64 {
        let diff: Vec<f64> = got
            .iter()
            .zip(expected.iter())
            .map(|(&g, &e)| g - e)
            .collect();
        let denom = l2_norm(expected);
        if denom == 0.0 {
            l2_norm(&diff)
        } else {
            l2_norm(&diff) / denom
        }
    }

    fn build_2d_grid_laplacian(gx: usize, gy: usize) -> CscMat {
        let n = gx * gy;
        let mut triplets = Vec::with_capacity(5 * n);
        for y in 0..gy {
            for x in 0..gx {
                let u = y * gx + x;
                triplets.push((u, u, 4.25 + 0.01 * ((u % 7) as f64)));
                if x + 1 < gx {
                    let v = y * gx + (x + 1);
                    triplets.push((u, v, -1.0));
                    triplets.push((v, u, -1.0));
                }
                if y + 1 < gy {
                    let v = (y + 1) * gx + x;
                    triplets.push((u, v, -0.95));
                    triplets.push((v, u, -0.95));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn three_phase_symbolic_and_refactor_match_fresh_factor_to_zero_ulp() {
        let a0 = build_2d_grid_laplacian(8, 8);
        let n = a0.nrows();

        // Build pattern with zero/indefinite numeric payloads to verify SymbolicSparseCholesky
        // depends purely on lower-triangle sparsity structure, not numeric SPD values.
        let mut pattern_triplets = Vec::new();
        for col in 0..n {
            if let Some((rows, _)) = a0.col_entries(col) {
                for &row in rows {
                    if row >= col {
                        pattern_triplets.push((row, col, if row == col { -2.0 } else { 0.0 }));
                    }
                }
            }
        }
        let pattern_mat = CscMat::from_triplets(n, n, &pattern_triplets).unwrap();
        let sym = SymbolicSparseCholesky::analyze(pattern_mat.as_view()).unwrap();
        let sym_inf =
            SymbolicSparseCholesky::analyze_with_dense_factor(pattern_mat.as_view(), f64::INFINITY)
                .unwrap();
        assert_eq!(sym.len(), n);
        assert!(!sym.is_empty());
        assert_eq!(sym.col_ptr()[n], sym.nnz_l());
        assert_eq!(sym.parent().len(), n);
        assert!(sym_inf.nnz_l() >= n);

        let mut ws = Workspace::with_capacity_bytes(sym.factor_workspace_bytes().unwrap()).unwrap();
        let mut chol = SparseCholesky::factor_with_symbolic(&sym, a0.as_view(), &mut ws).unwrap();
        let fresh0 = SparseCholesky::factor(&a0).unwrap();
        assert_eq!(chol.log_det().to_bits(), fresh0.log_det().to_bits());
        for (&u, &v) in chol.l_values.iter().zip(&fresh0.l_values) {
            assert_eq!(u.to_bits(), v.to_bits());
        }

        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin() + 0.5).collect();
        let x0 = chol.solve(&rhs).unwrap();
        let x0_fresh = fresh0.solve(&rhs).unwrap();
        for (&u, &v) in x0.iter().zip(&x0_fresh) {
            assert_eq!(u.to_bits(), v.to_bits());
        }

        // Transition across ordinary -> extreme 1e-300 -> extreme 1e300 -> ordinary with
        // arbitrarily changing strict-upper-triangle noise (`row < col`).
        for (iter, &scale) in [1.0_f64, 1e-300, 1e300, 2.5].iter().enumerate() {
            let mut next_triplets = Vec::new();
            for col in 0..n {
                if let Some((rows, vals)) = a0.col_entries(col) {
                    for (&row, &val) in rows.iter().zip(vals) {
                        if row == col {
                            next_triplets.push((
                                row,
                                col,
                                (val + 0.35 * (iter as f64) + 0.02 * ((col % 5) as f64)) * scale,
                            ));
                        } else if row > col {
                            next_triplets.push((
                                row,
                                col,
                                val * (1.0 - 0.05 * (iter as f64)) * scale,
                            ));
                        }
                    }
                }
            }
            // Arbitrary extra strict-upper-triangle entries must be ignored.
            if n >= 4 {
                next_triplets.push((0, n - 1, 777.0 * scale));
                next_triplets.push((1, n - 2, -333.0 * scale));
            }
            let a_next = CscMat::from_triplets(n, n, &next_triplets).unwrap();
            chol.refactor_into(a_next.as_view(), &mut ws).unwrap();
            let fresh = SparseCholesky::factor(&a_next).unwrap();

            assert_eq!(chol.log_det().to_bits(), fresh.log_det().to_bits());
            for (&u, &v) in chol.l_values.iter().zip(&fresh.l_values) {
                assert_eq!(u.to_bits(), v.to_bits());
            }
            let rhs_scaled: Vec<f64> = rhs.iter().map(|&v| v * scale).collect();
            let sol_refac = chol.solve(&rhs_scaled).unwrap();
            let sol_fresh = fresh.solve(&rhs_scaled).unwrap();
            for (&u, &v) in sol_refac.iter().zip(&sol_fresh) {
                assert_eq!(u.to_bits(), v.to_bits());
            }
        }

        // Upfront pattern mismatch, dimension mismatch, and non-positive diagonal errors
        // must fail closed while preserving the existing valid factorization intact.
        let prev_ld = chol.log_det();
        let prev_sol = chol.solve(&rhs).unwrap();

        let mut bad_pattern_triplets: Vec<(usize, usize, f64)> = pattern_triplets
            .iter()
            .map(|&(r, c, _)| (r, c, if r == c { 8.0 } else { -0.5 }))
            .collect();
        // Dropped off-diagonal lower entry must also fail closed while leaving `chol` intact.
        let dropped_triplets: Vec<(usize, usize, f64)> = bad_pattern_triplets
            .iter()
            .copied()
            .filter(|&(r, c, _)| r == c)
            .collect();
        let dropped_pattern = CscMat::from_triplets(n, n, &dropped_triplets).unwrap();
        assert!(matches!(
            chol.refactor_into(dropped_pattern.as_view(), &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(chol.log_det().to_bits(), prev_ld.to_bits());

        bad_pattern_triplets.push((n - 1, 0, -0.1));
        let bad_pattern = CscMat::from_triplets(n, n, &bad_pattern_triplets).unwrap();
        assert!(matches!(
            chol.refactor_into(bad_pattern.as_view(), &mut ws),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(chol.log_det().to_bits(), prev_ld.to_bits());
        assert_eq!(chol.solve(&rhs).unwrap(), prev_sol);

        let wrong_dim = CscMat::from_triplets(2, 2, &[(0, 0, 2.0), (1, 1, 2.0)]).unwrap();
        assert!(matches!(
            chol.refactor_into(wrong_dim.as_view(), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(chol.log_det().to_bits(), prev_ld.to_bits());

        // Mid-elimination Schur-complement non-SPD failure invalidates factor until recovered.
        let indef_2x2 =
            CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, 2.0), (1, 1, 1.0)]).unwrap();
        let good_2x2 =
            CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (1, 0, -1.0), (1, 1, 4.0)]).unwrap();
        let mut chol2 = SparseCholesky::factor(&good_2x2).unwrap();
        assert!(matches!(
            chol2.refactor_into(indef_2x2.as_view(), &mut ws),
            Err(Error::NotPositiveDefinite { .. })
        ));
        assert!(matches!(
            chol2.solve(&[1.0, 1.0]),
            Err(Error::InvalidInput { .. })
        ));
        // Recovering with a valid SPD matrix on the same pattern restores full usability.
        chol2.refactor_into(good_2x2.as_view(), &mut ws).unwrap();
        let rec = chol2.solve(&[3.0, 3.0]).unwrap();
        assert!((rec[0] - 1.0).abs() < 1e-14 && (rec[1] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn supernode_remainders_match_rank_one_inverse() {
        // A = I + u u^T has one dense supernode. Vary its size to exercise
        // each panel width, including panels with and without a shared tail.
        for n in 1..=15 {
            let u: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) / 8.0).collect();
            let mut entries = Vec::new();
            for j in 0..n {
                entries.push((j, j, 1.0 + u[j] * u[j]));
                for i in j + 1..n {
                    entries.push((i, j, u[i] * u[j]));
                }
            }
            let matrix = CscMat::from_triplets(n, n, &entries).unwrap();
            let chol = SparseCholesky::factor(&matrix).unwrap();
            assert!(!chol.fused);
            assert_eq!(chol.nnz_l(), n * (n + 1) / 2);
            let mut scratch = vec![37.0; n + 1];
            let mut x = vec![0.0; n];
            let denom = 1.0 + u.iter().map(|v| v * v).sum::<f64>();
            for i in 0..n {
                let mut b = vec![0.0; n];
                b[i] = 1.0;
                let mut expected = b.clone();
                for (xi, &uj) in expected.iter_mut().zip(&u) {
                    *xi -= u[i] * uj / denom;
                }
                chol.solve_into(&b, &mut x, &mut scratch).unwrap();
                assert!(rel_l2_err(&x, &expected) <= 1e-13);
                assert_eq!(scratch[n], 37.0);
            }
        }
    }

    #[test]
    fn sensitive_pivots_and_cancelling_products_use_fused_updates() {
        let gap = 2.0 * f64::EPSILON;
        let matrix =
            |d| CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, 1.0), (1, 1, d)]).unwrap();
        let chol = SparseCholesky::factor(&matrix(1.0 + gap)).unwrap();
        assert!(chol.fused);
        let x = chol.solve(&[0.0, gap]).unwrap();
        assert!(rel_l2_err(&x, &[-1.0, 1.0]) <= 1e-14);
        assert!(matches!(
            SparseCholesky::factor(&matrix(1.0)),
            Err(Error::NotPositiveDefinite { .. })
        ));

        // An isolated triangular update where the product overflows but
        // cancellation gives a representable result.
        let panel = super::Panel {
            cols: [&[1.0, 2.0]],
            rows: &[1],
        };
        let mut rhs = [f64::MAX, f64::MAX];
        panel.forward::<true>(&mut rhs, 0).unwrap();
        assert_eq!(rhs[1], -f64::MAX);
    }

    #[test]
    fn magnitude_validation_reports_first_nonfinite_and_preserves_output() {
        let matrix = build_2d_grid_laplacian(2, 2);
        let chol = SparseCholesky::factor(&matrix).unwrap();
        let mut x = [23.0; 4];
        let mut work = [0.0; 4];
        for bad in [f64::NEG_INFINITY, f64::from_bits(0xfff0_0000_0000_0001)] {
            let b = [f64::MAX, -0.0, bad, f64::NAN];
            assert!(matches!(
                chol.solve_into(&b, &mut x, &mut work),
                Err(Error::NonFiniteInput { index: 2, .. })
            ));
            assert_eq!(x, [23.0; 4]);
        }
    }

    #[test]
    fn sparse_cholesky_matches_dense_across_banded_grid_arrow_and_random_spd() {
        // 1. Banded SPD (pentadiagonal + off-band links, n = 48)
        let n_band = 48;
        let mut band_triplets = Vec::new();
        for i in 0..n_band {
            band_triplets.push((i, i, 6.0 + 0.1 * (i as f64)));
            for &(off, val) in &[(1_usize, -1.2), (2, 0.35), (5, -0.25)] {
                if i + off < n_band {
                    band_triplets.push((i, i + off, val));
                    band_triplets.push((i + off, i, val));
                }
            }
        }
        let banded_mat = CscMat::from_triplets(n_band, n_band, &band_triplets).unwrap();

        // 2. 2D grid Laplacians (10x10 and 20x20): also verify amd_order.estimated_lnz == chol.nnz_l()!
        let grid_10 = build_2d_grid_laplacian(10, 10);
        let grid_20 = build_2d_grid_laplacian(20, 20);

        // 3. Block-arrow SPD (hub block at indices 0..6 coupled to 60 sparse interior nodes)
        let n_hub = 6_usize;
        let n_leaf = 60_usize;
        let n_arrow = n_hub + n_leaf;
        let mut arrow_triplets = Vec::new();
        for i in 0..n_arrow {
            arrow_triplets.push((i, i, 15.0 + 0.05 * (i as f64)));
        }
        for h in 0..n_hub {
            for l in 0..n_leaf {
                let col = n_hub + l;
                if (h + l) % 2 == 0 {
                    let v = -0.18 * (1.0 + 0.1 * (h as f64));
                    arrow_triplets.push((h, col, v));
                    arrow_triplets.push((col, h, v));
                }
            }
        }
        for l in 0..(n_leaf - 1) {
            let u = n_hub + l;
            arrow_triplets.push((u, u + 1, -0.4));
            arrow_triplets.push((u + 1, u, -0.4));
        }
        let arrow_mat = CscMat::from_triplets(n_arrow, n_arrow, &arrow_triplets).unwrap();

        // 4. Deterministic pseudo-random diagonally-dominant SPD (n = 90)
        let n_rand = 90_usize;
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };
        let mut rand_triplets = Vec::new();
        let mut row_abs_sum = vec![0.0_f64; n_rand];
        for col in 0..n_rand {
            for row in (col + 1)..n_rand {
                if (next_u64() % 100) < 9 {
                    let mag = ((next_u64() >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5;
                    rand_triplets.push((row, col, mag));
                    rand_triplets.push((col, row, mag));
                    row_abs_sum[row] += mag.abs();
                    row_abs_sum[col] += mag.abs();
                }
            }
        }
        for (i, &s) in row_abs_sum.iter().enumerate() {
            rand_triplets.push((i, i, s + 2.5 + 0.03 * (i as f64)));
        }
        let rand_mat = CscMat::from_triplets(n_rand, n_rand, &rand_triplets).unwrap();

        for (label, mat) in [
            ("banded", &banded_mat),
            ("grid_10x10", &grid_10),
            ("grid_20x20", &grid_20),
            ("block_arrow", &arrow_mat),
            ("random_spd", &rand_mat),
        ] {
            let n = mat.nrows();
            let amd = amd_order_csc(mat.as_view()).unwrap();
            let chol = SparseCholesky::factor(mat).unwrap();

            assert_eq!(chol.len(), n);
            assert!(!chol.is_empty());
            assert_eq!(chol.perm(), amd.perm());
            assert_eq!(chol.inv_perm(), amd.inv_perm());
            assert_eq!(
                chol.nnz_l(),
                amd.estimated_lnz(),
                "{label}: symbolic estimated_lnz must equal numeric SparseCholesky::nnz_l()"
            );

            let dense = mat.to_dense_row_major().unwrap();
            let (dense_l, dense_log_det) = dense_cholesky_ref(&dense, n);

            let log_det_tol = 1e-12 * dense_log_det.abs().max(1.0);
            assert!(
                (chol.log_det() - dense_log_det).abs() <= log_det_tol,
                "{label}: log_det mismatch: sparse={} vs dense={dense_log_det}",
                chol.log_det()
            );

            let b: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.37).sin() - 0.5 * ((i as f64) * 0.19).cos())
                .collect();
            let x_expected = dense_chol_solve_ref(&dense_l, n, &b);
            let x_sparse = chol.solve(&b).unwrap();
            let x_convenience = mat.solve_spd_cholesky(&b).unwrap();

            assert!(
                rel_l2_err(&x_sparse, &x_expected) <= 1e-12,
                "{label}: relative error {} exceeded 1e-12",
                rel_l2_err(&x_sparse, &x_expected)
            );
            assert_eq!(x_sparse, x_convenience);

            // Also verify forward residual ||A x - b||_2 / ||b||_2 <= 1e-12
            let ax = spmv_csc(mat.as_view(), &x_sparse).unwrap();
            assert!(
                rel_l2_err(&ax, &b) <= 1e-12,
                "{label}: residual {} exceeded 1e-12",
                rel_l2_err(&ax, &b)
            );
        }
    }

    #[test]
    fn sparse_cholesky_lower_only_matches_full_and_ignores_strict_upper_noise() {
        let full = build_2d_grid_laplacian(6, 6);
        let n = full.nrows();

        let mut lower_only_triplets = Vec::new();
        let mut upper_noisy_triplets = Vec::new();
        for col in 0..n {
            if let Some((rows, vals)) = full.col_entries(col) {
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    if row >= col {
                        lower_only_triplets.push((row, col, val));
                        upper_noisy_triplets.push((row, col, val));
                    }
                }
            }
        }
        // Inject arbitrary extra entries into strict upper triangle (`row < col`):
        upper_noisy_triplets.push((0, n - 1, 999.0));
        upper_noisy_triplets.push((1, n - 2, -777.0));

        let lower_mat = CscMat::from_triplets(n, n, &lower_only_triplets).unwrap();
        let noisy_mat = CscMat::from_triplets(n, n, &upper_noisy_triplets).unwrap();

        let chol_full = SparseCholesky::factor(&full).unwrap();
        let chol_lower = SparseCholesky::factor(&lower_mat).unwrap();
        let chol_noisy = SparseCholesky::factor(&noisy_mat).unwrap();

        assert_eq!(chol_full.nnz_l(), chol_lower.nnz_l());
        assert_eq!(chol_full.nnz_l(), chol_noisy.nnz_l());
        assert_eq!(chol_full.log_det(), chol_lower.log_det());
        assert_eq!(chol_full.log_det(), chol_noisy.log_det());

        let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 2.0).collect();
        let x_full = chol_full.solve(&b).unwrap();
        let x_lower = chol_lower.solve(&b).unwrap();
        let x_noisy = chol_noisy.solve(&b).unwrap();
        assert_eq!(x_full, x_lower);
        assert_eq!(x_full, x_noisy);
    }

    #[test]
    fn mixed_scales_preserve_small_rhs_components() {
        let big = 2.0_f64.powi(800);
        for (small, expected) in [(2.0_f64.powi(-800), 1.0), (2.0_f64.powi(-274), 1.5)] {
            let a = CscMat::from_triplets(2, 2, &[(0, 0, big), (1, 1, small)]).unwrap();
            let chol = SparseCholesky::factor(&a).unwrap();
            assert_eq!(
                chol.solve(&[big, small * expected]).unwrap(),
                [1.0, expected]
            );
            assert_eq!(
                chol.solve(&[1.0, 1.0]).unwrap(),
                [big.recip(), small.recip()]
            );
            let mut x = [17.0, 23.0];
            assert!(matches!(
                chol.solve_into(&[2.0_f64.powi(-300), small], &mut x, &mut [0.0; 2]),
                Err(Error::NumericalInstability { .. })
            ));
            assert_eq!(x, [17.0, 23.0]);
        }
    }

    #[test]
    fn equilibrated_star_preserves_original_coordinates_and_log_det() {
        // A = S M S. M has unit leaf pivots and center Schur complement 4 - 3/4.
        let s = [2.0_f64.powi(400), 2.0_f64.powi(-400), 2.0_f64.powi(40), 1.0];
        let mut entries = vec![(0, 0, 4.0 * s[0] * s[0])];
        for i in 1..4 {
            entries.push((i, i, s[i] * s[i]));
            entries.push((i, 0, -0.5 * s[i] * s[0]));
        }
        let a = CscMat::from_triplets(4, 4, &entries).unwrap();
        let chol = SparseCholesky::factor(&a).unwrap();
        assert_ne!(chol.perm(), &[0, 1, 2, 3]);
        let b = [2.5 * s[0], 0.5 * s[1], 0.5 * s[2], 0.5 * s[3]];
        let x = chol.solve(&b).unwrap();
        for i in 0..4 {
            assert!((x[i] * s[i] - 1.0).abs() < 1e-14);
        }
        let expected = 3.25_f64.ln() + 80.0 * core::f64::consts::LN_2;
        assert!((chol.log_det() - expected).abs() < 1e-13);
    }

    #[test]
    fn tiny_second_pivot_distinguishes_opposite_determinant_signs() {
        let u = f64::EPSILON;
        let t = 2.0_f64.powi(-26);
        let factor = |x, y, z| {
            let a = CscMat::from_triplets(2, 2, &[(0, 0, x), (1, 1, y), (1, 0, z)]).unwrap();
            SparseCholesky::factor(&a)
        };
        // t^2 = u, so the determinants are exactly u^2 and -u^2.
        let chol = factor(1.0 + u, 1.0 + 2.0 * t + 2.0 * u, 1.0 + t + u).unwrap();
        assert!((chol.log_det() - 2.0 * u.ln()).abs() < 1e-13);
        assert!(matches!(
            factor(1.0, 1.0 + 2.0 * u, 1.0 + u),
            Err(Error::NotPositiveDefinite { .. })
        ));
    }

    #[test]
    fn rounded_positive_pivot_does_not_hide_singular_minor() {
        for d in [2.0, 3.0, 2.0_f64.powi(801)] {
            let a = CscMat::from_triplets(3, 3, &[(0, 0, d), (1, 0, d), (1, 1, d), (2, 2, 1.0)])
                .unwrap();
            assert!(matches!(
                SparseCholesky::factor(&a),
                Err(Error::NotPositiveDefinite { .. })
            ));
        }
    }

    #[test]
    fn component_underflow_does_not_commit_a_partial_solution() {
        let a = CscMat::from_triplets(2, 2, &[(0, 0, 4.), (1, 1, 4.)]).unwrap();
        let factor = SparseCholesky::factor(&a).unwrap();
        let mut x = [42., -42.];
        for big in [1., f64::MAX] {
            let result = factor.solve_into(&[big, f64::from_bits(1)], &mut x, &mut [0.; 2]);
            assert!(matches!(result, Err(Error::NumericalInstability { .. })));
            assert_eq!(x, [42., -42.]);
        }
    }

    #[test]
    fn sparse_cholesky_extreme_scales_1e_plus_minus_300_and_zero_rhs() {
        // A vector whose largest exponent field is zero may still be nonzero.
        let identity = CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
        let tiny = [-f64::from_bits(1), f64::from_bits(3)];
        assert_eq!(identity.solve_spd_cholesky(&tiny).unwrap(), tiny);

        let base = build_2d_grid_laplacian(5, 5);
        let n = base.nrows();
        let b_unit: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.3 * ((i as f64) * 0.5).sin())
            .collect();

        let base_chol = SparseCholesky::factor(&base).unwrap();
        let x_ref = base_chol.solve(&b_unit).unwrap();
        let base_log_det = base_chol.log_det();

        for &scale in &[1e-300_f64, 1e300_f64] {
            let mut scaled_triplets = Vec::new();
            for col in 0..n {
                if let Some((rows, vals)) = base.col_entries(col) {
                    for (&row, &val) in rows.iter().zip(vals.iter()) {
                        scaled_triplets.push((row, col, val * scale));
                    }
                }
            }
            let a_scaled = CscMat::from_triplets(n, n, &scaled_triplets).unwrap();
            let chol_scaled = SparseCholesky::factor(&a_scaled).unwrap();

            // 1. (scale * A) x = (scale * b) => x == x_ref
            let b_same_scale: Vec<f64> = b_unit.iter().map(|&v| v * scale).collect();
            let x_same = chol_scaled.solve(&b_same_scale).unwrap();
            assert!(
                rel_l2_err(&x_same, &x_ref) <= 1e-12,
                "scale={scale:e} same-scale RHS error={}",
                rel_l2_err(&x_same, &x_ref)
            );

            // 2. (scale * A) x = b_unit => x == x_ref / scale
            let x_unit_rhs = chol_scaled.solve(&b_unit).unwrap();
            let x_expected_scaled: Vec<f64> = x_ref.iter().map(|&v| v / scale).collect();
            assert!(
                rel_l2_err(&x_unit_rhs, &x_expected_scaled) <= 1e-12,
                "scale={scale:e} unit-RHS error={}",
                rel_l2_err(&x_unit_rhs, &x_expected_scaled)
            );

            // 3. log_det(scale * A) == log_det(A) + n * ln(scale)
            let expected_log_det = base_log_det + (n as f64) * scale.ln();
            let tol = 1e-12 * expected_log_det.abs().max(1.0);
            assert!(
                (chol_scaled.log_det() - expected_log_det).abs() <= tol,
                "scale={scale:e}: log_det={} vs expected={expected_log_det}",
                chol_scaled.log_det()
            );

            // 4. Zero RHS returns exact zeros
            let x_zero = chol_scaled.solve(&vec![0.0; n]).unwrap();
            assert_eq!(x_zero, vec![0.0; n]);
        }

        // Empty 0x0 edge case
        let empty = CscMat::zeros(0, 0).unwrap();
        let empty_sym = SymbolicSparseCholesky::analyze(empty.as_view()).unwrap();
        assert!(empty_sym.is_empty());
        assert_eq!(empty_sym.len(), 0);
        assert_eq!(empty_sym.nnz_l(), 0);
        let empty_chol = SparseCholesky::factor(&empty).unwrap();
        assert!(empty_chol.is_empty());
        assert_eq!(empty_chol.len(), 0);
        assert_eq!(empty_chol.nnz_l(), 0);
        assert_eq!(empty_chol.log_det(), 0.0);
        assert_eq!(empty_chol.solve(&[]).unwrap(), Vec::<f64>::new());
    }

    #[test]
    fn sparse_cholesky_rejects_non_spd_non_finite_and_mismatched_dimensions() {
        // 1. Missing / zero diagonal (e.g. upper-only off-diagonal matrix)
        let missing_diag = CscMat::from_triplets(2, 2, &[(0, 0, 2.0), (0, 1, -0.5)]).unwrap();
        assert!(matches!(
            SparseCholesky::factor(&missing_diag),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));
        let sym_missing = SymbolicSparseCholesky::analyze(missing_diag.as_view()).unwrap();
        assert!(matches!(
            SparseCholesky::factor_with_symbolic(
                &sym_missing,
                missing_diag.as_view(),
                &mut Workspace::new()
            ),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));

        // 2. Negative diagonal entry
        let neg_diag = CscMat::from_triplets(2, 2, &[(0, 0, 2.0), (1, 1, -1.0)]).unwrap();
        assert!(matches!(
            SparseCholesky::factor(&neg_diag),
            Err(Error::NotPositiveDefinite { pivot_index: 1, .. })
        ));

        // 3. Positive diagonal but indefinite Schur complement: [[1, 2], [2, 1]]
        let indefinite =
            CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, 2.0), (0, 1, 2.0), (1, 1, 1.0)])
                .unwrap();
        assert!(matches!(
            SparseCholesky::factor(&indefinite),
            Err(Error::NotPositiveDefinite { .. })
        ));

        // 4. Rectangular matrix
        let rect = CscMat::zeros(2, 3).unwrap();
        assert!(matches!(
            SymbolicSparseCholesky::analyze(rect.as_view()),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            SparseCholesky::factor(&rect),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            rect.solve_spd_cholesky(&[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));

        // 5. Non-finite RHS & dimension mismatches leaving `x` untouched
        let spd = CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (1, 0, -1.0), (1, 1, 4.0)]).unwrap();
        let chol = SparseCholesky::factor(&spd).unwrap();
        let mut x = vec![42.0, 99.0];
        let mut work = vec![0.0; 2];

        assert!(matches!(
            chol.solve_into(&[1.0, f64::NAN], &mut x, &mut work),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(x, vec![42.0, 99.0]);

        assert!(matches!(
            chol.solve_into(&[1.0, f64::INFINITY], &mut x, &mut work),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert_eq!(x, vec![42.0, 99.0]);

        assert!(matches!(
            chol.solve_into(&[1.0], &mut x, &mut work),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            chol.solve_into(&[1.0, 2.0], &mut x[..1], &mut work),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            chol.solve_into(&[1.0, 2.0], &mut x, &mut work[..1]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(x, vec![42.0, 99.0]);

        // Also verify CscView::new rejects NaN/Inf matrix values upfront
        assert!(matches!(
            CscView::new(1, 1, &[0, 1], &[0], &[f64::NAN]),
            Err(Error::NonFiniteInput { index: 0, .. })
        ));

        // 6. Genuine overflow (A ~ 1e-300, b ~ 1e300 => x ~ 1e600) and unrepresentable
        //    underflow (A ~ 1e300, b ~ 1e-300 => x ~ 1e-600) fail closed with
        //    Error::NumericalInstability while leaving `x` completely unmodified.
        let tiny_a =
            CscMat::from_triplets(2, 2, &[(0, 0, 2e-300), (1, 0, -0.5e-300), (1, 1, 2e-300)])
                .unwrap();
        let chol_tiny = SparseCholesky::factor(&tiny_a).unwrap();
        let mut x_guard = vec![17.0, -23.0];
        assert!(matches!(
            chol_tiny.solve_into(&[1e300, -1e300], &mut x_guard, &mut work),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(x_guard, vec![17.0, -23.0]);

        let huge_a =
            CscMat::from_triplets(2, 2, &[(0, 0, 2e300), (1, 0, -0.5e300), (1, 1, 2e300)]).unwrap();
        let chol_huge = SparseCholesky::factor(&huge_a).unwrap();
        assert!(matches!(
            chol_huge.solve_into(&[1e-300, -1e-300], &mut x_guard, &mut work),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(x_guard, vec![17.0, -23.0]);
    }
}
