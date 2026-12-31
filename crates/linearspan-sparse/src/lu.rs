//! Nonsymmetric sparse $L U$ factorization ($P D_r A D_c Q = L U$) with COLAMD
//! column ordering, supernodal left-looking panel BLAS-3 elimination, Eisenstat–Liu
//! symmetric structural pruning, threshold partial pivoting, exact binary
//! equilibration, and overflow-safe compensated log-determinant computation.

mod factor;
mod panel;
mod panel_bmod;
mod solve;
mod static_refactor;
mod symbolic;

pub use symbolic::SymbolicSparseLu;

use linearspan_core::arena::with_tls_workspace;
use linearspan_core::{Error, Result, Workspace};

use crate::csc::{CscMat, CscView};
use crate::filled_vec;

use factor::{reserve_amortized, validate_pivot_tol};

/// Default diagonal-preferring threshold partial-pivoting parameter ($\tau = 0.1$).
pub(crate) const DEFAULT_PIVOT_TOL: f64 = 0.1;

/// Left-looking supernodal sparse $L U$ factorization $P D_r A D_c Q = L U$ with
/// Eisenstat–Liu symmetric structural pruning, threshold partial pivoting, exact binary
/// row/column equilibration, and overflow-safe log-determinant computation.
///
/// - $L$ is unit lower triangular ($L_{kk} = 1$, $|L_{ik}| \le 1 / \tau$ for $i > k$).
/// - $U$ is upper triangular with nonzero diagonal pivots $U_{kk}$.
/// - $D_r = \operatorname{diag}(2^{r_0}, \dots, 2^{r_{n-1}})$ and
///   $D_c = \operatorname{diag}(2^{c_0}, \dots, 2^{c_{n-1}})$ are exact power-of-two
///   diagonal scalings (identity when all nonzero input entries lie in $[2^{-400}, 2^{400}]$).
/// - Permutations satisfy $(P \tilde{A} Q)_{k, m} = \tilde{A}_{\text{row\_perm}\[k\], \text{col\_perm}\[m\]}$.
#[derive(Debug, Clone)]
pub struct SparseLu {
    pub(crate) symbolic: SymbolicSparseLu,
    /// Number of completed supernodes `n_sup` (`0 <= n_sup <= n`).
    pub(crate) n_sup: usize,
    /// Supernode column boundaries `0..=n_sup` (`sup_col_ptr[0] == 0`, `sup_col_ptr[n_sup] == n`).
    /// Pre-allocated to length `n + 1` in `factor_with_symbolic` so `refactor_into` never reallocates.
    pub(crate) sup_col_ptr: Vec<usize>,
    /// Offsets into `l_sup_row_idx` for each supernode `0..=n_sup` (`h_s = sup_row_ptr[s+1] - sup_row_ptr[s]`).
    /// Pre-allocated to length `n + 1` in `factor_with_symbolic`.
    pub(crate) sup_row_ptr: Vec<usize>,
    /// Concatenated supernode row indices in permuted pivot coordinates (`0..n` after post-factor `pinv` remap):
    /// for supernode `s` (`n_s = s_1 - s_0`, `r_st = sup_row_ptr[s]`, `r_en = sup_row_ptr[s+1]`, `h_s = r_en - r_st`):
    /// - `l_sup_row_idx[r_st .. r_st + n_s]` holds `[s_0, s_0 + 1, ..., s_1 - 1]`.
    /// - `l_sup_row_idx[r_st + n_s .. r_en]` holds the `m_s = h_s - n_s` off-diagonal rows (`>= s_1`).
    pub(crate) l_sup_row_idx: Vec<u32>,
    /// Offsets into `l_sup_vals` for each supernode `0..=n_sup` (`sup_val_ptr[s+1] - sup_val_ptr[s] == h_s * n_s`).
    /// Pre-allocated to length `n + 1` in `factor_with_symbolic`.
    pub(crate) sup_val_ptr: Vec<usize>,
    /// Contiguous column-major dense supernode panels `M_s` (`h_s × n_s`, column stride `h_s`):
    /// for local column `c in 0..n_s` (`base = v_st + c * h_s`):
    /// - `M_s[0..=c, c]` stores `U_{s_0 + r, s_0 + c}` (with pivot `U_{kk}` at `base + c`).
    /// - `M_s[c+1..n_s, c]` stores unit-lower `L_{s_0 + r, s_0 + c}` (unit diagonal `1.0` implicit).
    /// - `M_s[n_s..h_s, c]` stores off-diagonal panel `L_21` (`m_s × n_s`).
    pub(crate) l_sup_vals: Vec<f64>,
    /// Compact CSC column pointers (`length n + 1`) for strictly off-supernode upper entries (`row < s_0`).
    pub(crate) u_col_ptr: Vec<usize>,
    /// Off-supernode upper row indices in permuted pivot coordinates (`row < s_0`).
    pub(crate) u_row_idx: Vec<u32>,
    /// Off-supernode upper numeric values.
    pub(crate) u_values: Vec<f64>,
    /// Diagonal pivots `U_{kk}` (`length n`).
    pub(crate) u_diag: Vec<f64>,
    /// Forward row permutation (`length n`, `(P A~)_{k, :} = A~_{row_perm[k], :}`).
    pub(crate) row_perm: Vec<usize>,
    pub(crate) scaled: bool,
    pub(crate) row_exps: Vec<i32>,
    pub(crate) col_exps: Vec<i32>,
    /// Stored nonzero count of unit lower-triangular `L` (including `n` unit diagonals).
    pub(crate) nnz_l_total: usize,
    /// Stored nonzero count of upper-triangular `U` (including `n` diagonal pivots).
    pub(crate) nnz_u_total: usize,
    pub(crate) log_abs_det: f64,
    pub(crate) det_sign: i8,
    pub(crate) valid: bool,
}

impl SparseLu {
    #[inline(always)]
    pub(crate) fn ensure_valid(&self) -> Result<()> {
        if !self.valid {
            return Err(Error::InvalidInput {
                detail: "SparseLu factor was invalidated by a failed refactor_into".to_owned(),
            });
        }
        Ok(())
    }

    /// Factorize a square nonsingular [`CscMat`] using [`SymbolicSparseLu::analyze`] and the
    /// default diagonal-preferring pivot threshold (`pivot_tol = 0.1`).
    ///
    /// # Errors
    ///
    /// Propagates all errors from [`Self::factor_view`].
    #[inline]
    pub fn factor(a: &CscMat) -> Result<Self> {
        Self::factor_view(a.as_view())
    }

    /// Factorize a square nonsingular [`CscView`] using [`SymbolicSparseLu::analyze_view`] and
    /// the default pivot threshold (`pivot_tol = 0.1`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `a` is not square, [`Error::SingularMatrix`] if
    /// `a` is structurally or numerically singular, [`Error::AllocationFailed`] on allocation
    /// failure, or [`Error::NumericalInstability`] if equilibration or elimination overflows.
    pub fn factor_view(a: CscView<'_, f64>) -> Result<Self> {
        let symbolic = SymbolicSparseLu::analyze_view(a)?;
        with_tls_workspace(|ws| {
            Self::factor_with_symbolic_prevalidated(&symbolic, a.values(), DEFAULT_PIVOT_TOL, ws)
        })
    }

    /// Factorize a square nonsingular [`CscMat`] with an explicit threshold partial-pivoting
    /// parameter `pivot_tol` ($\tau \in (0, 1]$).
    ///
    /// - `pivot_tol == 1.0` enforces strict partial pivoting ($|L_{ik}| \le 1$).
    /// - `pivot_tol in (0.0, 1.0)` prefers the unpivoted original diagonal entry
    ///   $i_{\text{diag}} = \text{col\_perm}\[k\]$ whenever $|x\[i_{\text{diag}}\]| \ge \tau \max_i |x\[i\]|$,
    ///   reducing fill-in on diagonally dominant and nearly symmetric sparsity structures.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `pivot_tol` is non-finite, `<= 0.0`, or `> 1.0`,
    /// [`Error::DimensionMismatch`] if `a` is not square, [`Error::SingularMatrix`] if `a` is
    /// singular, [`Error::AllocationFailed`] on allocation failure, or
    /// [`Error::NumericalInstability`] on intermediate overflow/underflow.
    pub fn factor_with_pivot_threshold(a: &CscMat, pivot_tol: f64) -> Result<Self> {
        validate_pivot_tol(pivot_tol)?;
        let view = a.as_view();
        let symbolic = SymbolicSparseLu::analyze_view(view)?;
        with_tls_workspace(|ws| {
            Self::factor_with_symbolic_prevalidated(&symbolic, view.values(), pivot_tol, ws)
        })
    }

    /// Factorize a square [`CscView`] reusing a precomputed [`SymbolicSparseLu`] column ordering
    /// and CSC pattern together with a caller-supplied [`Workspace`].
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `a.nrows() != symbolic.dim()` or
    ///   `a.ncols() != symbolic.dim()`,
    /// - [`Error::InvalidInput`] if `!(pivot_tol.is_finite() && pivot_tol > 0.0 && pivot_tol <= 1.0)`
    ///   or if `a`'s CSC sparsity pattern (`col_ptr` / `row_idx`) differs from `symbolic`,
    /// - [`Error::SingularMatrix`] if `a` is structurally or numerically singular,
    /// - [`Error::AllocationFailed`] if factor or workspace allocation fails, or
    /// - [`Error::NumericalInstability`] if binary equilibration or elimination overflows.
    pub fn factor_with_symbolic(
        symbolic: &SymbolicSparseLu,
        a: CscView<'_, f64>,
        pivot_tol: f64,
        ws: &mut Workspace,
    ) -> Result<Self> {
        let n = symbolic.dim();
        if a.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu matrix row count".to_owned(),
                expected: n,
                actual: a.nrows(),
            });
        }
        if a.ncols() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseLu matrix column count".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        validate_pivot_tol(pivot_tol)?;
        symbolic.matches_pattern(a)?;
        Self::factor_with_symbolic_prevalidated(symbolic, a.values(), pivot_tol, ws)
    }

    fn factor_with_symbolic_prevalidated(
        symbolic: &SymbolicSparseLu,
        a_values: &[f64],
        pivot_tol: f64,
        ws: &mut Workspace,
    ) -> Result<Self> {
        let n = symbolic.dim();
        let mut l_sup_row_idx = Vec::new();
        let mut l_sup_vals = Vec::new();
        let mut u_row_idx = Vec::new();
        let mut u_values = Vec::new();
        let hint = a_values.len();
        let (l_idx_cap, l_val_cap, u_cap) = if symbolic.inner.use_supernodal {
            (
                hint.saturating_mul(2),
                hint.saturating_mul(6),
                hint.saturating_mul(5),
            )
        } else {
            (hint, hint.saturating_mul(2), hint)
        };
        reserve_amortized(&mut l_sup_row_idx, l_idx_cap)?;
        reserve_amortized(&mut l_sup_vals, l_val_cap)?;
        reserve_amortized(&mut u_row_idx, u_cap)?;
        reserve_amortized(&mut u_values, u_cap)?;

        // Always allocate fixed-length `n + 1` pointer arrays and length-`n` equilibration vectors
        // up front so subsequent `refactor_into` calls (including ordinary <-> extreme-scale
        // transitions) perform strictly 0 heap allocations.
        let mut lu = Self {
            symbolic: symbolic.clone(),
            n_sup: 0,
            sup_col_ptr: filled_vec(n + 1, 0_usize)?,
            sup_row_ptr: filled_vec(n + 1, 0_usize)?,
            l_sup_row_idx,
            sup_val_ptr: filled_vec(n + 1, 0_usize)?,
            l_sup_vals,
            u_col_ptr: filled_vec(n + 1, 0_usize)?,
            u_row_idx,
            u_values,
            u_diag: filled_vec(n, 0.0_f64)?,
            row_perm: filled_vec(n, 0_usize)?,
            scaled: false,
            row_exps: filled_vec(n, 0_i32)?,
            col_exps: filled_vec(n, 0_i32)?,
            nnz_l_total: 0,
            nnz_u_total: 0,
            log_abs_det: 0.0,
            det_sign: 1,
            valid: false,
        };
        lu.refactor_prevalidated(a_values, pivot_tol, ws)?;
        Ok(lu)
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation [`Self::refactor_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the aligned byte sum overflows `isize::MAX`.
    #[inline]
    pub fn refactor_workspace_bytes(&self) -> Result<usize> {
        self.symbolic.factor_workspace_bytes()
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation [`Self::solve_into`]
    /// and [`Self::solve_transpose_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if the aligned byte sum overflows `isize::MAX`.
    #[inline]
    pub fn solve_workspace_bytes(&self) -> Result<usize> {
        self.symbolic.solve_workspace_bytes()
    }

    /// Exact [`Workspace`] byte capacity required for zero-allocation [`Self::solve_mat_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `self.dim() * ncols` or the aligned byte sum
    /// overflows `isize::MAX`.
    #[inline]
    pub fn solve_mat_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        self.symbolic.solve_mat_workspace_bytes(ncols)
    }

    /// Exact-compensated natural logarithm of the absolute determinant $\ln |\det(A)|$,
    /// adjusted for binary row/column equilibration so extreme scales ($10^{\pm 300}$) and
    /// large dimensions ($N \ge 70{,}000$) never overflow or underflow.
    ///
    /// Returns `0.0` for `dim == 0`, and `f64::NAN` if invalidated by a failed
    /// [`Self::refactor_into`].
    #[inline]
    #[must_use]
    pub const fn log_abs_det(&self) -> f64 {
        self.log_abs_det
    }

    /// Exact determinant sign $\operatorname{sign}(\det A) \in \{+1, -1\}$ incorporating row
    /// permutation cycle parity, column permutation cycle parity, and
    /// $\prod_k \operatorname{sign}(U_{kk})$.
    ///
    /// Returns `+1` for `dim == 0`, and `0` if invalidated by a failed [`Self::refactor_into`].
    #[inline]
    #[must_use]
    pub const fn det_sign(&self) -> i8 {
        self.det_sign
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Total number of stored nonzeros in unit lower-triangular $L$ (including the $n$ unit
    /// diagonal entries; `0` when `dim == 0` or invalidated).
    #[inline]
    #[must_use]
    pub fn nnz_l(&self) -> usize {
        if self.valid { self.nnz_l_total } else { 0 }
    }

    /// Total number of stored nonzeros in upper-triangular $U$ (including the $n$ diagonal
    /// pivots; `0` when `dim == 0` or invalidated).
    #[inline]
    #[must_use]
    pub fn nnz_u(&self) -> usize {
        if self.valid { self.nnz_u_total } else { 0 }
    }

    /// Forward row permutation slice of length `n`
    /// (`(P \tilde{A})_{k, :} = \tilde{A}_{\text{row\_perm}[k], :}`).
    #[inline]
    #[must_use]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }

    /// Column permutation slice of length `n`
    /// (`(\tilde{A} Q)_{:, k} = \tilde{A}_{:, \text{col\_perm}[k]}`).
    #[inline]
    #[must_use]
    pub fn col_perm(&self) -> &[usize] {
        self.symbolic.col_perm()
    }

    /// Borrow the associated [`SymbolicSparseLu`] analysis.
    #[inline]
    #[must_use]
    pub fn symbolic(&self) -> &SymbolicSparseLu {
        &self.symbolic
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::norm::scale_by_pow2_exp;
    use linearspan_core::{Error, Mat, MatMut, MatRef, Workspace, l2_norm};

    use crate::csc::{CscMat, CscView};
    use crate::spmv::{spmv_csc, spmv_t_csc_into};

    use super::{SparseLu, SymbolicSparseLu};

    fn rel_residual(a: &CscMat, x: &[f64], b: &[f64]) -> f64 {
        let ax = spmv_csc(a.as_view(), x).unwrap();
        let diff: Vec<f64> = ax.iter().zip(b).map(|(u, v)| u - v).collect();
        let denom = l2_norm(b).max(1e-300);
        l2_norm(&diff) / denom
    }

    fn rel_residual_t(a: &CscMat, x: &[f64], b: &[f64]) -> f64 {
        let mut atx = vec![0.0_f64; a.ncols()];
        spmv_t_csc_into(a.as_view(), x, &mut atx).unwrap();
        let diff: Vec<f64> = atx.iter().zip(b).map(|(u, v)| u - v).collect();
        let denom = l2_norm(b).max(1e-300);
        l2_norm(&diff) / denom
    }

    fn build_directed_convection_2d(side: usize, alpha: f64) -> CscMat {
        let n = side * side;
        let mut triplets = Vec::with_capacity(5 * n);
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                triplets.push((u, u, 4.5 + 0.03 * ((u % 7) as f64)));
                if c + 1 < side {
                    triplets.push((u, u + 1, -1.0 - alpha));
                    triplets.push((u + 1, u, -1.0 + alpha));
                }
                if r + 1 < side {
                    triplets.push((u, u + side, -0.9 - 0.5 * alpha));
                    triplets.push((u + side, u, -0.9 + 0.5 * alpha));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    fn build_advection_diffusion_3d(side: usize, alpha: f64) -> CscMat {
        let n = side * side * side;
        let mut triplets = Vec::with_capacity(7 * n);
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let u = (z * side + y) * side + x;
                    triplets.push((u, u, 6.4 + 0.02 * ((u % 5) as f64)));
                    if x + 1 < side {
                        triplets.push((u, u + 1, -1.0 - alpha));
                        triplets.push((u + 1, u, -1.0 + alpha));
                    }
                    if y + 1 < side {
                        triplets.push((u, u + side, -1.0 - 0.6 * alpha));
                        triplets.push((u + side, u, -1.0 + 0.6 * alpha));
                    }
                    if z + 1 < side {
                        triplets.push((u, u + side * side, -1.0 - 0.3 * alpha));
                        triplets.push((u + side * side, u, -1.0 + 0.3 * alpha));
                    }
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    fn build_directed_ring_graph(n: usize, k_out: usize, weight: f64) -> CscMat {
        let mut triplets = Vec::with_capacity(n * (k_out + 1));
        let step = 1.0 / (k_out as f64);
        for i in 0..n {
            triplets.push((i, i, 1.0));
            for d in 1..=k_out {
                let j = (i + d * 3 - 1) % n;
                if j != i {
                    triplets.push((i, j, -weight * step));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    fn build_directed_knn_splitmix(n: usize, k_neighbors: usize, rho: f64, seed: u64) -> CscMat {
        let mut state = seed;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut triplets = Vec::with_capacity(n * (k_neighbors + 1));
        let w = -rho / (k_neighbors as f64);
        let mut picked = Vec::with_capacity(k_neighbors);
        for i in 0..n {
            triplets.push((i, i, 1.0));
            picked.clear();
            while picked.len() < k_neighbors {
                let cand = (next_u64() as usize) % n;
                if cand != i && !picked.contains(&cand) {
                    picked.push(cand);
                    triplets.push((i, cand, w));
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn empty_0x0_and_1x1_edge_cases() {
        let empty = CscMat::zeros(0, 0).unwrap();
        let sym0 = SymbolicSparseLu::analyze(&empty).unwrap();
        assert_eq!(sym0.dim(), 0);
        assert_eq!(sym0.nnz_a(), 0);
        assert!(sym0.col_perm().is_empty());
        assert!(sym0.col_inv_perm().is_empty());
        assert_eq!(sym0.factor_workspace_bytes().unwrap(), 0);
        assert_eq!(sym0.solve_workspace_bytes().unwrap(), 0);
        assert_eq!(sym0.solve_mat_workspace_bytes(5).unwrap(), 0);

        let lu0 = SparseLu::factor(&empty).unwrap();
        assert_eq!(lu0.dim(), 0);
        assert_eq!(lu0.nnz_l(), 0);
        assert_eq!(lu0.nnz_u(), 0);
        assert_eq!(lu0.log_abs_det(), 0.0);
        assert_eq!(lu0.det_sign(), 1);
        assert_eq!(lu0.solve(&[]).unwrap(), Vec::<f64>::new());
        assert_eq!(lu0.solve_transpose(&[]).unwrap(), Vec::<f64>::new());
        let rhs0 = Mat::zeros(0, 4);
        let sol0 = lu0.solve_mat(rhs0.as_ref()).unwrap();
        assert_eq!(sol0.shape(), (0, 4));

        // 1x1 negative scalar
        let a1 = CscMat::from_triplets(1, 1, &[(0, 0, -3.5)]).unwrap();
        let lu1 = SparseLu::factor(&a1).unwrap();
        assert_eq!(lu1.dim(), 1);
        assert_eq!(lu1.nnz_l(), 1);
        assert_eq!(lu1.nnz_u(), 1);
        assert_eq!(lu1.det_sign(), -1);
        assert!((lu1.log_abs_det() - 3.5_f64.ln()).abs() <= 1e-15);
        assert_eq!(lu1.solve(&[7.0]).unwrap(), vec![-2.0]);
        assert_eq!(lu1.solve_transpose(&[7.0]).unwrap(), vec![-2.0]);

        // 1x1 singular
        let z1 = CscMat::from_triplets(1, 1, &[(0, 0, 0.0)]).unwrap();
        assert!(matches!(
            SparseLu::factor(&z1),
            Err(Error::SingularMatrix { .. })
        ));

        // 1x1 extreme subnormal-adjacent negative scalar
        let tiny = CscMat::from_triplets(1, 1, &[(0, 0, -2.0e-305)]).unwrap();
        let lu_tiny = SparseLu::factor(&tiny).unwrap();
        assert_eq!(lu_tiny.det_sign(), -1);
        assert!((lu_tiny.log_abs_det() - (2.0e-305_f64).ln()).abs() <= 1e-12);
        let x_tiny = lu_tiny.solve(&[-6.0e-305]).unwrap();
        assert!((x_tiny[0] - 3.0).abs() <= 1e-14);
    }

    #[test]
    fn permutation_and_zero_diagonal_matrices_match_exact_det_and_solve() {
        // 5-cycle permutation: det = +1, zero diagonal everywhere
        let perm5 = [1, 2, 3, 4, 0];
        let trips5: Vec<(usize, usize, f64)> = perm5
            .iter()
            .enumerate()
            .map(|(r, &c)| (r, c, 1.0))
            .collect();
        let p5 = CscMat::from_triplets(5, 5, &trips5).unwrap();
        let lu5 = SparseLu::factor(&p5).unwrap();
        assert_eq!(lu5.det_sign(), 1);
        assert!(lu5.log_abs_det().abs() <= 1e-14);
        let b5 = [1.5, -2.0, 3.25, -4.5, 5.75];
        let x5 = lu5.solve(&b5).unwrap();
        assert!(rel_residual(&p5, &x5, &b5) <= 1e-15);
        let xt5 = lu5.solve_transpose(&b5).unwrap();
        assert!(rel_residual_t(&p5, &xt5, &b5) <= 1e-15);

        // 4-cycle permutation: det = -1, tested with custom reversed column order
        let perm4 = [1, 2, 3, 0];
        let trips4: Vec<(usize, usize, f64)> = perm4
            .iter()
            .enumerate()
            .map(|(r, &c)| (r, c, 2.0))
            .collect();
        let p4 = CscMat::from_triplets(4, 4, &trips4).unwrap();
        let sym4 = SymbolicSparseLu::analyze_with_order(p4.as_view(), &[3, 2, 1, 0]).unwrap();
        assert_eq!(sym4.col_perm(), &[3, 2, 1, 0]);
        assert_eq!(sym4.col_inv_perm(), &[3, 2, 1, 0]);
        let mut ws = Workspace::new();
        let lu4 = SparseLu::factor_with_symbolic(&sym4, p4.as_view(), 0.1, &mut ws).unwrap();
        assert_eq!(lu4.det_sign(), -1);
        assert!((lu4.log_abs_det() - (16.0_f64).ln()).abs() <= 1e-14);
        let b4 = [4.0, -6.0, 8.0, -10.0];
        let x4 = lu4.solve(&b4).unwrap();
        assert!(rel_residual(&p4, &x4, &b4) <= 1e-15);

        // Saddle-point matrix with zero top-left block
        let saddle = CscMat::from_triplets(
            4,
            4,
            &[
                (0, 2, 1.0),
                (0, 3, 2.0),
                (1, 2, -1.0),
                (1, 3, 1.0),
                (2, 0, 3.0),
                (2, 1, 1.0),
                (2, 2, 4.0),
                (3, 0, -2.0),
                (3, 1, 5.0),
                (3, 3, 3.0),
            ],
        )
        .unwrap();
        let lu_s = SparseLu::factor(&saddle).unwrap();
        let bs = [1.0, -2.0, 3.0, 4.0];
        let xs = lu_s.solve(&bs).unwrap();
        assert!(rel_residual(&saddle, &xs, &bs) <= 1e-14);
        let xts = lu_s.solve_transpose(&bs).unwrap();
        assert!(rel_residual_t(&saddle, &xts, &bs) <= 1e-14);
    }

    #[test]
    fn nonsymmetric_convection_and_threshold_pivoting_01_vs_10() {
        let a = build_directed_convection_2d(10, 0.75);
        let n = a.nrows();
        let lu_01 = SparseLu::factor_with_pivot_threshold(&a, 0.1).unwrap();
        let lu_10 = SparseLu::factor_with_pivot_threshold(&a, 1.0).unwrap();

        assert!(lu_01.symbolic.inner.use_supernodal);
        assert!(lu_01.n_sup < n, "expected relaxed supernodes on 10x10 grid");
        assert_eq!(lu_01.det_sign(), lu_10.det_sign());
        assert!((lu_01.log_abs_det() - lu_10.log_abs_det()).abs() <= 1e-12);

        let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.25).collect();
        let x_01 = lu_01.solve(&b).unwrap();
        let x_10 = lu_10.solve(&b).unwrap();
        assert!(rel_residual(&a, &x_01, &b) <= 1e-13);
        assert!(rel_residual(&a, &x_10, &b) <= 1e-13);
        let xt_01 = lu_01.solve_transpose(&b).unwrap();
        let xt_10 = lu_10.solve_transpose(&b).unwrap();
        assert!(rel_residual_t(&a, &xt_01, &b) <= 1e-13);
        assert!(rel_residual_t(&a, &xt_10, &b) <= 1e-13);

        // Invalid pivot_tol rejected cleanly
        for bad_tol in [
            0.0,
            -0.0,
            -0.5,
            1.0001,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(matches!(
                SparseLu::factor_with_pivot_threshold(&a, bad_tol),
                Err(Error::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn supernodal_odd_sizes_3d_pde_and_simplicial_gate() {
        // 1. Tridiagonal N = 40 stays on the O(n) simplicial path.
        let n_tri = 40_usize;
        let mut tri_trips = Vec::with_capacity(3 * n_tri);
        for i in 0..n_tri {
            tri_trips.push((i, i, 4.0 + 0.05 * (i as f64)));
            if i + 1 < n_tri {
                tri_trips.push((i, i + 1, -1.2));
                tri_trips.push((i + 1, i, -0.8));
            }
        }
        let tri = CscMat::from_triplets(n_tri, n_tri, &tri_trips).unwrap();
        let sym_tri = SymbolicSparseLu::analyze(&tri).unwrap();
        assert!(!sym_tri.inner.use_supernodal);
        let lu_tri = SparseLu::factor(&tri).unwrap();
        assert_eq!(lu_tri.n_sup, n_tri);
        let b_tri: Vec<f64> = (0..n_tri).map(|i| (i as f64) * 0.13 - 1.0).collect();
        assert!(rel_residual(&tri, &lu_tri.solve(&b_tri).unwrap(), &b_tri) <= 1e-13);
        assert!(rel_residual_t(&tri, &lu_tri.solve_transpose(&b_tri).unwrap(), &b_tri) <= 1e-13);

        // 2. Odd & neighboring sizes N in {199, 200, 201} directed k-NN exercising supernodal panel LU.
        for n in [199_usize, 200, 201] {
            let a = build_directed_knn_splitmix(n, 5, 0.75, 9701 + n as u64);
            let sym = SymbolicSparseLu::analyze(&a).unwrap();
            assert!(sym.inner.use_supernodal);
            let ws_bytes = sym.factor_workspace_bytes().unwrap();
            let mut ws = Workspace::with_capacity_bytes(ws_bytes).unwrap();
            let lu01 = SparseLu::factor_with_symbolic(&sym, a.as_view(), 0.1, &mut ws).unwrap();
            assert!(lu01.n_sup < n, "expected supernodes for k-NN n={n}");
            assert_eq!(ws.capacity_bytes(), ws_bytes);

            let lu10 = SparseLu::factor_with_symbolic(&sym, a.as_view(), 1.0, &mut ws).unwrap();
            assert_eq!(lu01.det_sign(), lu10.det_sign());
            assert!((lu01.log_abs_det() - lu10.log_abs_det()).abs() <= 1e-11);

            let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin() + 0.5).collect();
            assert!(rel_residual(&a, &lu01.solve(&b).unwrap(), &b) <= 1e-13);
            assert!(rel_residual_t(&a, &lu01.solve_transpose(&b).unwrap(), &b) <= 1e-13);
            assert!(rel_residual(&a, &lu10.solve(&b).unwrap(), &b) <= 1e-13);
        }

        // 3. 3D advection-diffusion (6^3 = 216) exercising wide BLAS-3 Tier-2C updates & refactor.
        let a3d = build_advection_diffusion_3d(6, 0.45);
        let a3d_alt = build_advection_diffusion_3d(6, -0.35);
        let n3d = a3d.nrows();
        let sym3d = SymbolicSparseLu::analyze(&a3d).unwrap();
        assert!(sym3d.inner.use_supernodal);
        let req3d = sym3d.factor_workspace_bytes().unwrap();
        let mut ws3d = Workspace::with_capacity_bytes(req3d).unwrap();
        let mut lu3d =
            SparseLu::factor_with_symbolic(&sym3d, a3d.as_view(), 0.1, &mut ws3d).unwrap();
        assert!(lu3d.n_sup < n3d / 2, "expected wide supernodes on 3D PDE");
        let b3d: Vec<f64> = (0..n3d).map(|i| ((i as f64) * 0.19).cos() + 0.4).collect();
        assert!(rel_residual(&a3d, &lu3d.solve(&b3d).unwrap(), &b3d) <= 1e-13);
        assert!(rel_residual_t(&a3d, &lu3d.solve_transpose(&b3d).unwrap(), &b3d) <= 1e-13);

        lu3d.refactor_into(a3d_alt.as_view(), 0.1, &mut ws3d)
            .unwrap();
        assert_eq!(ws3d.capacity_bytes(), req3d);
        assert!(rel_residual(&a3d_alt, &lu3d.solve(&b3d).unwrap(), &b3d) <= 1e-13);
        assert!(rel_residual_t(&a3d_alt, &lu3d.solve_transpose(&b3d).unwrap(), &b3d) <= 1e-13);
    }

    #[test]
    fn forced_cancellation_with_eisenstat_liu_pruning_stays_exact() {
        // Construct a 5x5 matrix where Schur elimination cancels both a U entry and an L entry
        // to exact 0.0 while downstream columns still depend transitively on the pruned row.
        let a = CscMat::from_triplets(
            5,
            5,
            &[
                (0, 0, 2.0),
                (1, 0, 2.0),
                (3, 0, 4.0),
                (0, 1, 1.0),
                (1, 1, 2.0),
                (2, 1, 1.0),
                (3, 1, 2.0), // after col 0: 2 - 2*1 = 0.0 exact cancellation in L[:, 1]
                (0, 2, 1.0),
                (1, 2, 1.0), // after col 0: 1 - 1*1 = 0.0 exact cancellation in U[1, 2]
                (2, 2, 3.0),
                (4, 2, 1.0),
                (1, 3, 2.0),
                (3, 3, 5.0),
                (4, 3, -1.0),
                (2, 4, 2.0),
                (3, 4, 1.0),
                (4, 4, 6.0),
            ],
        )
        .unwrap();
        let sym = SymbolicSparseLu::analyze_with_order(a.as_view(), &[0, 1, 2, 3, 4]).unwrap();
        let mut ws = Workspace::new();
        let lu = SparseLu::factor_with_symbolic(&sym, a.as_view(), 0.1, &mut ws).unwrap();
        let b = [1.0, -2.0, 3.5, 0.5, -4.0];
        let x = lu.solve(&b).unwrap();
        assert!(rel_residual(&a, &x, &b) <= 1e-14);
        let xt = lu.solve_transpose(&b).unwrap();
        assert!(rel_residual_t(&a, &xt, &b) <= 1e-14);

        // Supernodal-sized (n = 40) block-diagonal embedding of the exact cancellation pattern
        // coupled to a dense supernode core.
        let n_big = 40_usize;
        let mut trips = Vec::new();
        for blk in 0..8 {
            let off = blk * 5;
            for (r, c, v) in [
                (0, 0, 2.0),
                (1, 0, 2.0),
                (3, 0, 4.0),
                (0, 1, 1.0),
                (1, 1, 2.0),
                (2, 1, 1.0),
                (3, 1, 2.0),
                (0, 2, 1.0),
                (1, 2, 1.0),
                (2, 2, 3.0),
                (4, 2, 1.0),
                (1, 3, 2.0),
                (3, 3, 5.0),
                (4, 3, -1.0),
                (2, 4, 2.0),
                (3, 4, 1.0),
                (4, 4, 6.0),
            ] {
                trips.push((off + r, off + c, v));
            }
            if blk + 1 < 8 {
                trips.push((off + 4, off + 5, 0.5));
                trips.push((off + 5, off + 4, -0.25));
            }
        }
        let a_big = CscMat::from_triplets(n_big, n_big, &trips).unwrap();
        let sym_big = SymbolicSparseLu::analyze(&a_big).unwrap();
        assert!(sym_big.inner.use_supernodal);
        let lu_big = SparseLu::factor(&a_big).unwrap();
        let b_big: Vec<f64> = (0..n_big)
            .map(|i| ((i as f64) * 0.43).sin() + 0.2)
            .collect();
        assert!(rel_residual(&a_big, &lu_big.solve(&b_big).unwrap(), &b_big) <= 1e-13);
        assert!(rel_residual_t(&a_big, &lu_big.solve_transpose(&b_big).unwrap(), &b_big) <= 1e-13);
    }

    #[test]
    fn structurally_and_numerically_singular_matrices_fail_closed() {
        // Zero row
        let zero_row =
            CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (2, 1, 2.0), (2, 2, 3.0)]).unwrap();
        assert!(matches!(
            SparseLu::factor(&zero_row),
            Err(Error::SingularMatrix { .. })
        ));

        // Zero column
        let zero_col =
            CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (1, 0, 2.0), (2, 2, 3.0)]).unwrap();
        assert!(matches!(
            SparseLu::factor(&zero_col),
            Err(Error::SingularMatrix { .. })
        ));

        // Hall-deficient structural singularity (cols 0 and 1 only touch row 0)
        let hall = CscMat::from_triplets(
            3,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 2.0),
                (0, 2, 1.0),
                (1, 2, 3.0),
                (2, 2, 4.0),
            ],
        )
        .unwrap();
        assert!(matches!(
            SparseLu::factor(&hall),
            Err(Error::SingularMatrix { .. })
        ));

        // Numerically singular row-stochastic I - W on both simplicial (n=24) and supernodal (n=64) sizes.
        for n in [24_usize, 64] {
            for k_out in [3_usize, 4, 7] {
                let sing = build_directed_ring_graph(n, k_out, 1.0);
                assert!(matches!(
                    SparseLu::factor(&sing),
                    Err(Error::SingularMatrix { .. })
                ));
            }
        }
    }

    #[test]
    fn refactor_into_preserves_on_upfront_error_and_invalidates_on_singular_mid_factor() {
        for n in [20_usize, 64] {
            let a0 = build_directed_ring_graph(n, 4, 0.25);
            let sym = SymbolicSparseLu::analyze(&a0).unwrap();
            let mut ws = Workspace::new();
            let mut lu = SparseLu::factor_with_symbolic(&sym, a0.as_view(), 0.1, &mut ws).unwrap();

            let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5 - 3.0).collect();
            let x0 = lu.solve(&b).unwrap();
            let det0 = lu.log_abs_det();
            let sign0 = lu.det_sign();

            // 1. Valid refactor on same pattern with a different parameter
            let a1 = build_directed_ring_graph(n, 4, 0.7);
            lu.refactor_into(a1.as_view(), 0.1, &mut ws).unwrap();
            let x1 = lu.solve(&b).unwrap();
            assert!(rel_residual(&a1, &x1, &b) <= 1e-13);
            let det1 = lu.log_abs_det();
            let sign1 = lu.det_sign();

            // 2. Upfront errors (dimension mismatch, bad pivot_tol, pattern mismatch) preserve `lu`!
            let wrong_dim =
                CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]).unwrap();
            assert!(matches!(
                lu.refactor_into(wrong_dim.as_view(), 0.1, &mut ws),
                Err(Error::DimensionMismatch { .. })
            ));
            assert!(matches!(
                lu.refactor_into(a1.as_view(), 0.0, &mut ws),
                Err(Error::InvalidInput { .. })
            ));
            let diff_pattern = build_directed_ring_graph(n, 3, 0.5);
            assert!(matches!(
                lu.refactor_into(diff_pattern.as_view(), 0.1, &mut ws),
                Err(Error::InvalidInput { .. })
            ));
            assert_eq!(lu.log_abs_det(), det1);
            assert_eq!(lu.det_sign(), sign1);
            assert_eq!(lu.solve(&b).unwrap(), x1);

            // 3. Singular matrix on the SAME pattern invalidates `lu` (fail-closed)
            let a_sing = build_directed_ring_graph(n, 4, 1.0);
            assert!(matches!(
                lu.refactor_into(a_sing.as_view(), 0.1, &mut ws),
                Err(Error::SingularMatrix { .. })
            ));
            assert!(lu.log_abs_det().is_nan());
            assert_eq!(lu.det_sign(), 0);
            assert!(matches!(lu.solve(&b), Err(Error::InvalidInput { .. })));
            assert!(matches!(
                lu.solve_transpose(&b),
                Err(Error::InvalidInput { .. })
            ));

            // 4. Subsequent valid refactor recovers `lu` cleanly
            lu.refactor_into(a0.as_view(), 0.1, &mut ws).unwrap();
            assert!((lu.log_abs_det() - det0).abs() <= 1e-13);
            assert_eq!(lu.det_sign(), sign0);
            let x0_rec = lu.solve(&b).unwrap();
            let diff: Vec<f64> = x0.iter().zip(&x0_rec).map(|(u, v)| u - v).collect();
            assert!(l2_norm(&diff) <= 1e-13 * l2_norm(&x0).max(1.0));
        }
    }

    #[test]
    fn solve_mat_supports_col_major_row_major_strided_and_atomic_errors() {
        let a = build_directed_convection_2d(6, 0.4);
        let n = a.nrows();
        let lu = SparseLu::factor(&a).unwrap();
        let mut ws = Workspace::new();

        for nrhs in [0_usize, 1, 3, 4, 5, 8, 9, 13, 17] {
            let rhs_cm = Mat::from_fn(n, nrhs, |i, j| {
                if j == 2 {
                    0.0
                } else {
                    ((i * 5 + j * 11) as f64 * 0.23).sin() - 0.4 * ((i + j) as f64).cos()
                }
            });
            let sol_cm = lu.solve_mat(rhs_cm.as_ref()).unwrap();
            assert_eq!(sol_cm.shape(), (n, nrhs));

            // Row-major RHS -> strided padded row-major output
            let rhs_rm = Mat::from_fn_row_major(n, nrhs, |i, j| rhs_cm[(i, j)]);
            let out_rs = nrhs + 2;
            let mut raw_rm = vec![99.0_f64; n * out_rs + 3];
            {
                let out_view =
                    MatMut::from_strided_slice_mut(&mut raw_rm[1..], n, nrhs, out_rs, 1).unwrap();
                lu.solve_mat_into(rhs_rm.as_ref(), out_view, &mut ws)
                    .unwrap();
            }
            assert_eq!(raw_rm[0], 99.0);

            // General strided RHS (rs=2, cs=2*n+3) -> general strided output
            let gs_rs = 2_usize;
            let gs_cs = 2 * n + 3;
            let mut raw_rhs_gs = vec![0.0_f64; nrhs * gs_cs + n * gs_rs + 1];
            for j in 0..nrhs {
                for i in 0..n {
                    raw_rhs_gs[i * gs_rs + j * gs_cs] = rhs_cm[(i, j)];
                }
            }
            let mut raw_out_gs = vec![-55.0_f64; nrhs * gs_cs + n * gs_rs + 1];
            {
                let rhs_view =
                    MatRef::from_strided_slice(&raw_rhs_gs, n, nrhs, gs_rs, gs_cs).unwrap();
                let out_view =
                    MatMut::from_strided_slice_mut(&mut raw_out_gs, n, nrhs, gs_rs, gs_cs).unwrap();
                lu.solve_mat_into(rhs_view, out_view, &mut ws).unwrap();
            }

            for c in 0..nrhs {
                let b_col: Vec<f64> = (0..n).map(|i| rhs_cm[(i, c)]).collect();
                let x_ref = lu.solve(&b_col).unwrap();
                let denom = l2_norm(&x_ref).max(1.0);
                let got_cm: Vec<f64> = (0..n).map(|i| sol_cm[(i, c)]).collect();
                let got_rm: Vec<f64> = (0..n).map(|i| raw_rm[1 + i * out_rs + c]).collect();
                let got_gs: Vec<f64> = (0..n).map(|i| raw_out_gs[i * gs_rs + c * gs_cs]).collect();
                for got in [got_cm, got_rm, got_gs] {
                    let diff: Vec<f64> = got.iter().zip(&x_ref).map(|(u, v)| u - v).collect();
                    assert!(l2_norm(&diff) / denom <= 1e-13);
                }
            }
        }

        // Atomic staging check: overflow in column 9 leaves `out` completely untouched
        let tiny_a = CscMat::from_triplets(2, 2, &[(0, 0, 1e-300), (1, 1, 1e-300)]).unwrap();
        let lu_tiny = SparseLu::factor(&tiny_a).unwrap();
        let rhs_bad = Mat::from_fn(2, 10, |_, j| if j == 9 { 1e300 } else { 1e-300 });
        let mut sentinel = vec![42.0_f64; 20];
        let out_mut = MatMut::from_col_major_slice_mut(&mut sentinel, 2, 10).unwrap();
        assert!(matches!(
            lu_tiny.solve_mat_into(rhs_bad.as_ref(), out_mut, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(sentinel.iter().all(|&v| v == 42.0));
    }

    #[test]
    fn extreme_scales_subnormals_and_wide_exponent_fallback() {
        // 1. Uniform 1e-300 and 1e+300 nonsymmetric grids across both simplicial (4x4) and supernodal (8x8)
        for side in [4_usize, 8] {
            let base = build_directed_convection_2d(side, 0.35);
            let base_lu = SparseLu::factor(&base).unwrap();
            let n = base.nrows();
            let b_unit: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 1.0).collect();
            let x_unit = base_lu.solve(&b_unit).unwrap();

            for exp in [-996_i32, 996_i32] {
                let (nr, nc, cp, ri, mut vals) = base.clone().into_parts();
                for v in &mut vals {
                    *v = scale_by_pow2_exp(*v, exp);
                }
                let scaled_mat = CscMat::new(nr, nc, cp, ri, vals).unwrap();
                let lu_s = SparseLu::factor(&scaled_mat).unwrap();
                assert_eq!(lu_s.det_sign(), base_lu.det_sign());
                let expected_log_det =
                    base_lu.log_abs_det() + (n as f64) * (f64::from(exp)) * core::f64::consts::LN_2;
                assert!(
                    (lu_s.log_abs_det() - expected_log_det).abs()
                        <= 1e-12 * expected_log_det.abs().max(1.0)
                );
                let b_scaled: Vec<f64> =
                    b_unit.iter().map(|&v| scale_by_pow2_exp(v, exp)).collect();
                let x_s = lu_s.solve(&b_scaled).unwrap();
                let diff: Vec<f64> = x_s.iter().zip(&x_unit).map(|(u, v)| u - v).collect();
                assert!(l2_norm(&diff) / l2_norm(&x_unit) <= 1e-12);
            }

            // 1b. Refactor transition: ordinary -> 2^-996 -> ordinary on same symbolic pattern
            let ws_req = base_lu.refactor_workspace_bytes().unwrap();
            let mut ws_scale = Workspace::with_capacity_bytes(ws_req).unwrap();
            let mut lu_trans = SparseLu::factor_with_symbolic(
                base_lu.symbolic(),
                base.as_view(),
                0.1,
                &mut ws_scale,
            )
            .unwrap();
            let (nr, nc, cp, ri, mut vals_tiny) = base.clone().into_parts();
            for v in &mut vals_tiny {
                *v = scale_by_pow2_exp(*v, -996);
            }
            let tiny_grid = CscMat::new(nr, nc, cp, ri, vals_tiny).unwrap();
            lu_trans
                .refactor_into(tiny_grid.as_view(), 0.1, &mut ws_scale)
                .unwrap();
            let b_tiny: Vec<f64> = b_unit.iter().map(|&v| scale_by_pow2_exp(v, -996)).collect();
            let x_tiny = lu_trans.solve(&b_tiny).unwrap();
            let diff_tiny: Vec<f64> = x_tiny.iter().zip(&x_unit).map(|(u, v)| u - v).collect();
            assert!(l2_norm(&diff_tiny) / l2_norm(&x_unit) <= 1e-12);
            lu_trans
                .refactor_into(base.as_view(), 0.1, &mut ws_scale)
                .unwrap();
            assert_eq!(ws_scale.capacity_bytes(), ws_req);
            assert!((lu_trans.log_abs_det() - base_lu.log_abs_det()).abs() <= 1e-13);
            let x_back = lu_trans.solve(&b_unit).unwrap();
            let diff_back: Vec<f64> = x_back.iter().zip(&x_unit).map(|(u, v)| u - v).collect();
            assert!(l2_norm(&diff_back) / l2_norm(&x_unit) <= 1e-13);
        }

        // 2. 600-decade mixed-scale nonsymmetric 2x2:
        //    [[1e-300, 1e300], [2e-300, 3e300]] * [1e300, 1e-300] = [2.0, 5.0]
        let mixed = CscMat::from_triplets(
            2,
            2,
            &[(0, 0, 1e-300), (0, 1, 1e300), (1, 0, 2e-300), (1, 1, 3e300)],
        )
        .unwrap();
        let lu_m = SparseLu::factor(&mixed).unwrap();
        assert_eq!(lu_m.det_sign(), 1);
        assert!(lu_m.log_abs_det().abs() <= 1e-12);
        let x_m = lu_m.solve(&[2.0, 5.0]).unwrap();
        assert!((x_m[0] / 1e300 - 1.0).abs() <= 1e-14);
        assert!((x_m[1] / 1e-300 - 1.0).abs() <= 1e-14);
        let xt_m = lu_m.solve_transpose(&[3e-300, 4e300]).unwrap();
        assert!((xt_m[0] - 1.0).abs() <= 1e-14);
        assert!((xt_m[1] - 1.0).abs() <= 1e-14);

        // 3. Super-wide subnormal-to-huge diagonal exercising Tier-C wide fallback
        let s_lo = scale_by_pow2_exp(1.0, -1050);
        let s_hi = scale_by_pow2_exp(1.0, 1020);
        let wide = CscMat::from_triplets(2, 2, &[(0, 0, s_lo), (1, 1, s_hi)]).unwrap();
        let lu_w = SparseLu::factor(&wide).unwrap();
        let b_w = [scale_by_pow2_exp(1.0, -500), scale_by_pow2_exp(1.0, 500)];
        let x_w = lu_w.solve(&b_w).unwrap();
        assert_eq!(x_w[0], scale_by_pow2_exp(1.0, 550));
        assert_eq!(x_w[1], scale_by_pow2_exp(1.0, -520));

        // 4. Genuine whole-vector underflow & overflow fail closed leaving `out` untouched
        let huge = CscMat::from_triplets(2, 2, &[(0, 0, 1e300), (1, 1, 1e300)]).unwrap();
        let lu_huge = SparseLu::factor(&huge).unwrap();
        let mut ws = Workspace::new();
        let mut out = [7.0, 8.0];
        assert!(matches!(
            lu_huge.solve_into(&[1e-300, 1e-300], &mut out, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out, [7.0, 8.0]);

        // 5. Non-finite RHS fails closed leaving `out` untouched
        assert!(matches!(
            lu_huge.solve_into(&[1.0, f64::NAN], &mut out, &mut ws),
            Err(Error::NonFiniteInput { .. })
        ));
        assert_eq!(out, [7.0, 8.0]);

        // 6. Invalid `analyze_with_order` permutations fail closed
        let view = mixed.as_view();
        assert!(matches!(
            SymbolicSparseLu::analyze_with_order(view, &[0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            SymbolicSparseLu::analyze_with_order(view, &[0, 2]),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            SymbolicSparseLu::analyze_with_order(view, &[1, 1]),
            Err(Error::InvalidInput { .. })
        ));

        // 7. Non-square matrix rejected
        let rect = CscMat::zeros(2, 3).unwrap();
        assert!(matches!(
            SymbolicSparseLu::analyze(&rect),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            SparseLu::factor(&rect),
            Err(Error::DimensionMismatch { .. })
        ));

        // 8. `CscView::new` path directly into `factor_view`
        let cp = [0, 2, 4];
        let ri = [0, 1, 0, 1];
        let vals = [2.0, 1.0, -1.0, 3.0];
        let v = CscView::new(2, 2, &cp, &ri, &vals).unwrap();
        let lu_v = SparseLu::factor_view(v).unwrap();
        assert_eq!(lu_v.det_sign(), 1);
        assert!((lu_v.log_abs_det() - 7.0_f64.ln()).abs() <= 1e-14);
    }
}
