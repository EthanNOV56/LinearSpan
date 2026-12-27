//! Exact power-of-two diagonally equilibrated SPD Cholesky factorization
//! ([`EquilibratedCholesky`]) and stabilization policies ([`CholeskyJitterPolicy`]).

use linearspan_blas::blas1::with_fma;
use linearspan_core::{
    Col, ColMut, ColRef, Error, ExactAccumulator, Execution, Mat, MatMut, MatRef, Par, Result,
    Workspace, arena::with_tls_workspace, auto_factor_par, auto_gemm_par, two_prod,
    validate_finite_mat_named, validate_finite_slice_named,
};

use super::{CHOL_SMALL_THRESHOLD, Cholesky, check_dim_eq, validate_triangle, zero_strict_upper};
use crate::{
    equilibration::{Solve, SolveRange, TriSolveKind, scaling_lost_bits},
    ilog2_floor_pos, pow2_f64, scale_by_pow2_exp, validate_non_empty_square_mat,
};

/// Maximum dimension using a stack array for precomputed power-of-two equilibration multipliers.
const STACK_DMULT_MAX: usize = 512;

/// Stabilization policy for [`EquilibratedCholesky`] when an input covariance or precision matrix
/// is mildly indefinite or singular from floating-point roundoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CholeskyJitterPolicy {
    /// Strictly reject non-positive-definite matrices with [`Error::NotPositiveDefinite`] and add
    /// zero diagonal jitter (default).
    Strict,
    /// Retry with ascending diagonal jitter factors applied to the equilibrated $O(1)$-diagonal
    /// matrix $C = D A D$, accepting the smallest jitter that yields an SPD factor.
    AdaptiveRelative {
        /// Initial relative diagonal jitter on $C$ (must be finite and `> 0.0`, e.g. `1e-12`).
        initial_jitter: f64,
        /// Multiplicative growth factor per retry (must be finite and `> 1.0`, e.g. `100.0`).
        growth: f64,
        /// Maximum number of jittered retries (`>= 1`, e.g. `4` for `1e-12, 1e-10, 1e-8, 1e-6`).
        max_retries: usize,
    },
}

impl Default for CholeskyJitterPolicy {
    #[inline]
    fn default() -> Self {
        Self::Strict
    }
}

impl CholeskyJitterPolicy {
    /// Standard adaptive relative jitter schedule (`1e-12, 1e-10, 1e-8, 1e-6`) on the
    /// equilibrated matrix $C$.
    #[inline]
    #[must_use]
    pub const fn default_adaptive() -> Self {
        Self::AdaptiveRelative {
            initial_jitter: 1e-12,
            growth: 100.0,
            max_retries: 4,
        }
    }

    fn validate(self) -> Result<()> {
        let Self::AdaptiveRelative {
            initial_jitter,
            growth,
            max_retries,
        } = self
        else {
            return Ok(());
        };
        let invalid = |detail: String| Err(Error::InvalidInput { detail });
        if !initial_jitter.is_finite() || initial_jitter <= 0.0 {
            return invalid(format!(
                "CholeskyJitterPolicy::AdaptiveRelative initial_jitter must be finite > 0, got {initial_jitter}"
            ));
        }
        if !growth.is_finite() || growth <= 1.0 {
            return invalid(format!(
                "CholeskyJitterPolicy::AdaptiveRelative growth must be finite > 1, got {growth}"
            ));
        }
        if max_retries == 0 {
            return invalid(
                "CholeskyJitterPolicy::AdaptiveRelative max_retries must be >= 1".to_owned(),
            );
        }
        Ok(())
    }
}

/// Flags returned by the single-pass fast power-of-two lower-triangle equilibration stream.
struct FastScaleFlags {
    valid_input: bool,
    finite_scaled: bool,
    subnormal_hit: bool,
    off_nz: u64,
    all_diag_pos: bool,
}

#[inline(always)]
fn stream_scaled_col_major_inner(
    src: &[f64],
    ld: usize,
    dst: &mut [f64],
    d_mult: &[f64],
    n: usize,
) -> FastScaleFlags {
    const ABS_MASK: u64 = u64::MAX >> 1;
    let mut valid_input = true;
    let mut finite_scaled = true;
    let mut subnormal_hit = false;
    let mut off_nz = 0_u64;
    let mut all_diag_pos = true;

    for j in 0..n {
        let dj = d_mult[j];
        let src_col = &src[j * ld + j..j * ld + n];
        let dst_col = &mut dst[j * n + j..j * n + n];
        let dm_col = &d_mult[j..n];

        let x0 = src_col[0];
        valid_input &= x0.is_finite();
        let s0 = x0 * (dj * dm_col[0]);
        finite_scaled &= s0.is_finite();
        subnormal_hit |= (x0 != 0.0) & (s0.abs() <= f64::MIN_POSITIVE);
        all_diag_pos &= s0 > 0.0;
        dst_col[0] = s0;

        for ((slot, &x), &di) in dst_col[1..].iter_mut().zip(&src_col[1..]).zip(&dm_col[1..]) {
            valid_input &= x.is_finite();
            off_nz |= x.to_bits() & ABS_MASK;
            let s = x * (dj * di);
            finite_scaled &= s.is_finite();
            subnormal_hit |= (x != 0.0) & (s.abs() <= f64::MIN_POSITIVE);
            *slot = s;
        }
    }

    FastScaleFlags {
        valid_input,
        finite_scaled,
        subnormal_hit,
        off_nz,
        all_diag_pos,
    }
}

#[inline(always)]
fn stream_scaled_row_major_inner(
    src: &[f64],
    ld: usize,
    dst: &mut [f64],
    d_mult: &[f64],
    n: usize,
) -> FastScaleFlags {
    const ABS_MASK: u64 = u64::MAX >> 1;
    let mut valid_input = true;
    let mut finite_scaled = true;
    let mut subnormal_hit = false;
    let mut off_nz = 0_u64;
    let mut all_diag_pos = true;

    for i in 0..n {
        let di = d_mult[i];
        let src_row = &src[i * ld..=i * ld + i];
        for j in 0..i {
            let x = src_row[j];
            valid_input &= x.is_finite();
            off_nz |= x.to_bits() & ABS_MASK;
            let s = x * (di * d_mult[j]);
            finite_scaled &= s.is_finite();
            subnormal_hit |= (x != 0.0) & (s.abs() <= f64::MIN_POSITIVE);
            dst[j * n + i] = s;
        }
        let x_diag = src_row[i];
        valid_input &= x_diag.is_finite();
        let s_diag = x_diag * (di * di);
        finite_scaled &= s_diag.is_finite();
        subnormal_hit |= (x_diag != 0.0) & (s_diag.abs() <= f64::MIN_POSITIVE);
        all_diag_pos &= s_diag > 0.0;
        dst[i * n + i] = s_diag;
    }

    FastScaleFlags {
        valid_input,
        finite_scaled,
        subnormal_hit,
        off_nz,
        all_diag_pos,
    }
}

#[cold]
fn verify_direct_scaling_error(a: MatRef<'_, f64>, diag_exps: &[i32]) -> Result<()> {
    let n = a.nrows();
    for j in 0..n {
        let ej = diag_exps[j];
        for i in j..n {
            let value = a[(i, j)];
            let shift = diag_exps[i] + ej;
            let scaled = scale_by_pow2_exp(value, shift);
            if !scaled.is_finite() {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: scaled,
                });
            }
            if scaling_lost_bits(value, scaled, shift) {
                return Err(Error::NumericalInstability {
                    detail: "Cholesky equilibration would discard input bits".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Stream `C = D A D` directly into `l` from `a` when `entry(i, j) == (a[(i, j)], 0)` (no adjust),
/// validating lower-triangle finiteness in the same pass and returning `(is_diagonal, all_diag_pos)`.
fn populate_direct_equilibrated(
    a: MatRef<'_, f64>,
    l: &mut Mat<f64>,
    diag_exps: &[i32],
    min_exp: i32,
    max_exp: i32,
) -> Result<(bool, bool)> {
    let n = a.nrows();
    if min_exp >= -500
        && max_exp <= 500
        && let Some(dst) = l.try_as_col_major_slice_mut()
    {
        let mut stack_mult = [0.0_f64; STACK_DMULT_MAX];
        let mut heap_mult = Vec::new();
        let d_mult: &mut [f64] = if n <= STACK_DMULT_MAX {
            &mut stack_mult[..n]
        } else {
            crate::reuse::reserve(&mut heap_mult, n)?;
            heap_mult.resize(n, 0.0);
            &mut heap_mult
        };
        for (slot, &e) in d_mult.iter_mut().zip(diag_exps) {
            *slot = pow2_f64(e);
        }

        let flags = if let Some((src, ld)) = a.try_strided_col_major() {
            Some(with_fma(
                #[inline(always)]
                || stream_scaled_col_major_inner(src, ld, dst, d_mult, n),
            ))
        } else if let Some((src, ld)) = a.try_strided_row_major() {
            Some(with_fma(
                #[inline(always)]
                || stream_scaled_row_major_inner(src, ld, dst, d_mult, n),
            ))
        } else {
            None
        };

        if let Some(flags) = flags {
            if !flags.valid_input {
                validate_triangle("a", a)?;
            }
            if !flags.finite_scaled || flags.subnormal_hit {
                verify_direct_scaling_error(a, diag_exps)?;
            }
            return Ok((flags.off_nz == 0, flags.all_diag_pos));
        }
    }

    // General fallback: validates finiteness first, then applies exact `scale_by_pow2_exp`.
    validate_triangle("a", a)?;
    populate_entry_equilibrated(l, diag_exps, |i, j| (a[(i, j)], 0))
}

fn populate_entry_equilibrated(
    l: &mut Mat<f64>,
    diag_exps: &[i32],
    entry: impl Fn(usize, usize) -> (f64, i32),
) -> Result<(bool, bool)> {
    let n = diag_exps.len();
    let mut diagonal = true;
    let mut all_diag_pos = true;
    for j in 0..n {
        let ej = diag_exps[j];
        for i in j..n {
            let (value, adjust) = entry(i, j);
            let shift = diag_exps[i] + ej + adjust;
            let scaled = scale_by_pow2_exp(value, shift);
            if !scaled.is_finite() {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: scaled,
                });
            }
            if scaling_lost_bits(value, scaled, shift) {
                return Err(Error::NumericalInstability {
                    detail: "Cholesky equilibration would discard input bits".to_owned(),
                });
            }
            if i == j {
                all_diag_pos &= scaled > 0.0;
            } else {
                diagonal &= scaled == 0.0;
            }
            l[(i, j)] = scaled;
        }
    }
    Ok((diagonal, all_diag_pos))
}

#[cold]
#[allow(
    clippy::too_many_arguments,
    reason = "Cold adaptive-jitter retry re-streams equilibrated entries directly into the single factor matrix."
)]
fn retry_with_jitter(
    mut l: Mat<f64>,
    diag_exps: Vec<i32>,
    par: Par,
    initial_jitter: f64,
    growth: f64,
    max_retries: usize,
    first_err: Error,
    entry: impl Fn(usize, usize) -> (f64, i32),
) -> Result<EquilibratedCholesky> {
    let n = diag_exps.len();
    let mut jitter = initial_jitter;
    let mut ws = Workspace::new();
    for _attempt in 0..max_retries {
        if !jitter.is_finite() {
            break;
        }
        for j in 0..n {
            let ej = diag_exps[j];
            for i in j..n {
                let (value, adjust) = entry(i, j);
                let shift = diag_exps[i] + ej + adjust;
                let scaled = scale_by_pow2_exp(value, shift);
                l[(i, j)] = if i == j { scaled + jitter } else { scaled };
            }
        }
        if Cholesky::factor_in_place(l.as_mut(), par, &mut ws).is_ok() {
            return Ok(EquilibratedCholesky {
                limits: SolveRange::new_lower(l.as_ref())?,
                chol_c: Cholesky::from_lower(l),
                diag_exps,
                applied_jitter: jitter,
            });
        }
        jitter *= growth;
    }
    Err(first_err)
}

/// Diagonally equilibrated SPD Cholesky factorization $A = D^{-1} C D^{-1}$ ($C = L_C L_C^\top$)
/// using exact power-of-two diagonal scaling $D = \operatorname{diag}(2^{e_i})$.
///
/// Diagonal scaling must preserve every bit of the lower triangle. If a
/// nonzero entry would lose bits, factorization returns
/// [`Error::NumericalInstability`]. Optional [`CholeskyJitterPolicy`]
/// applies to the scaled matrix. For a diagonal matrix with no applied
/// jitter, solves divide directly by the original diagonal.
///
/// When a common scale is insufficient, the solver tracks an exponent
/// per row through both triangular solves. For more than 128 rows,
/// factors that use triangular solves reserve 16 bytes per row for this
/// fallback. Concurrent fallback solves on the same factor share a lock.
/// Ordinary solves take no lock. Clones own independent storage.
#[derive(Debug, Clone)]
pub struct EquilibratedCholesky {
    limits: SolveRange,
    chol_c: Cholesky,
    /// Exact binary exponents `e_i` such that $D = \operatorname{diag}(2^{e_i})$ and $C = D A D$.
    diag_exps: Vec<i32>,
    /// Diagonal jitter applied to the equilibrated matrix $C$ (`0.0` when strict or unnecessary).
    applied_jitter: f64,
}

impl EquilibratedCholesky {
    /// Strictly factor `a` using exact power-of-two diagonal equilibration and zero jitter
    /// ([`CholeskyJitterPolicy::Strict`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NotPositiveDefinite`], [`Error::AllocationFailed`], or
    /// [`Error::NumericalInstability`].
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        Self::factor_with_par_and_policy(
            a,
            auto_factor_par(a.nrows(), a.ncols()),
            CholeskyJitterPolicy::Strict,
        )
    }

    /// Factor `a` using exact power-of-two diagonal equilibration and the requested
    /// [`CholeskyJitterPolicy`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NotPositiveDefinite`], [`Error::AllocationFailed`], or
    /// [`Error::NumericalInstability`].
    pub fn factor_with_policy(a: MatRef<'_, f64>, policy: CholeskyJitterPolicy) -> Result<Self> {
        Self::factor_with_par_and_policy(a, auto_factor_par(a.nrows(), a.ncols()), policy)
    }

    /// Factor `a` using exact power-of-two diagonal equilibration, explicit parallelism policy
    /// `par`, and stabilization policy `policy`.
    ///
    /// Reads strictly the lower triangle ($i \ge j$) of `a`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`], [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::NotPositiveDefinite`], [`Error::AllocationFailed`], or
    /// [`Error::NumericalInstability`].
    pub fn factor_with_par_and_policy(
        a: MatRef<'_, f64>,
        par: Par,
        policy: CholeskyJitterPolicy,
    ) -> Result<Self> {
        policy.validate()?;
        let n = validate_non_empty_square_mat("EquilibratedCholesky::factor", a)?;
        n.checked_mul(n).ok_or_else(|| Error::InvalidInput {
            detail: "Cholesky matrix size overflows usize".to_owned(),
        })?;
        let strict = matches!(policy, CholeskyJitterPolicy::Strict);

        let mut max_pos = 0.0_f64;
        let mut diag_finite = true;
        for i in 0..n {
            let d = a[(i, i)];
            diag_finite &= d.is_finite();
            if d > max_pos {
                max_pos = d;
            }
        }
        if !diag_finite || (!strict && max_pos <= 0.0) {
            validate_triangle("a", a)?;
            if !strict && max_pos <= 0.0 {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: 0,
                    pivot_value: a[(0, 0)],
                });
            }
        }

        let fallback_exp = if max_pos > 0.0 {
            -ilog2_floor_pos(max_pos).div_euclid(2)
        } else {
            0
        };
        let mut diag_exps = vec![0_i32; n];
        let mut min_exp = i32::MAX;
        let mut max_exp = i32::MIN;
        for (i, slot) in diag_exps.iter_mut().enumerate() {
            let d = a[(i, i)];
            let e = if d > 0.0 {
                -ilog2_floor_pos(d).div_euclid(2)
            } else if strict {
                validate_triangle("a", a)?;
                return Err(Error::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: d,
                });
            } else {
                fallback_exp
            };
            *slot = e;
            min_exp = min_exp.min(e);
            max_exp = max_exp.max(e);
        }

        let mut l = match Mat::<f64>::try_zeros(n, n) {
            Ok(mat) => mat,
            Err(err) => {
                validate_triangle("a", a)?;
                return Err(err);
            }
        };

        let (diagonal, all_diag_pos) =
            populate_direct_equilibrated(a, &mut l, &diag_exps, min_exp, max_exp)?;

        Self::finish_equilibrated(
            a,
            l,
            diag_exps,
            diagonal,
            all_diag_pos,
            par,
            policy,
            |i, j| (a[(i, j)], 0),
        )
    }

    // The validated lower triangle may come from an average of both
    // triangles. Fold its binary exponent into the equilibration shift
    // before rounding. The diagonal must be unchanged.
    pub(crate) fn factor_validated(
        a: MatRef<'_, f64>,
        par: Par,
        policy: CholeskyJitterPolicy,
        entry: impl Fn(usize, usize) -> (f64, i32),
    ) -> Result<Self> {
        let n = a.nrows();
        let strict = matches!(policy, CholeskyJitterPolicy::Strict);
        let max_pos = (0..n).fold(0.0_f64, |acc, i| acc.max(a[(i, i)]));
        if !strict && max_pos <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: 0,
                pivot_value: a[(0, 0)],
            });
        }
        let fallback_exp = if max_pos > 0.0 {
            -ilog2_floor_pos(max_pos).div_euclid(2)
        } else {
            0
        };
        let mut diag_exps = vec![0_i32; n];
        for (i, slot) in diag_exps.iter_mut().enumerate() {
            let d = a[(i, i)];
            *slot = if d > 0.0 {
                -ilog2_floor_pos(d).div_euclid(2)
            } else if strict {
                return Err(Error::NotPositiveDefinite {
                    pivot_index: i,
                    pivot_value: d,
                });
            } else {
                fallback_exp
            };
        }

        let mut l = Mat::<f64>::try_zeros(n, n)?;
        let (diagonal, all_diag_pos) = populate_entry_equilibrated(&mut l, &diag_exps, &entry)?;
        Self::finish_equilibrated(a, l, diag_exps, diagonal, all_diag_pos, par, policy, entry)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Shared single-Mat finalization avoids duplicating diagonal, Cholesky, and jitter paths."
    )]
    fn finish_equilibrated(
        a: MatRef<'_, f64>,
        mut l: Mat<f64>,
        diag_exps: Vec<i32>,
        diagonal: bool,
        all_diag_pos: bool,
        par: Par,
        policy: CholeskyJitterPolicy,
        entry: impl Fn(usize, usize) -> (f64, i32),
    ) -> Result<Self> {
        let n = l.nrows();
        if diagonal && all_diag_pos {
            for i in 0..n {
                l[(i, i)] = l[(i, i)].sqrt();
            }
            return Ok(Self {
                limits: SolveRange::diagonal(a)?,
                chol_c: Cholesky::from_lower(l),
                diag_exps,
                applied_jitter: 0.0,
            });
        }

        let factor_res = with_tls_workspace(|ws| {
            if n <= CHOL_SMALL_THRESHOLD {
                Cholesky::factor_in_place(l.as_mut(), par, ws)
            } else {
                let res = Cholesky::factor_prepared(l.as_mut(), None, false, par, ws);
                if res.is_ok() {
                    zero_strict_upper(&mut l.as_mut(), par);
                }
                res
            }
        });

        match factor_res {
            Ok(()) => Ok(Self {
                limits: if diagonal {
                    SolveRange::diagonal(a)?
                } else {
                    SolveRange::new_lower(l.as_ref())?
                },
                chol_c: Cholesky::from_lower(l),
                diag_exps,
                applied_jitter: 0.0,
            }),
            Err(first_err) => {
                let CholeskyJitterPolicy::AdaptiveRelative {
                    initial_jitter,
                    growth,
                    max_retries,
                } = policy
                else {
                    return Err(first_err);
                };
                retry_with_jitter(
                    l,
                    diag_exps,
                    par,
                    initial_jitter,
                    growth,
                    max_retries,
                    first_err,
                    entry,
                )
            }
        }
    }

    /// Matrix dimension $n$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.chol_c.dim()
    }

    /// Relative diagonal jitter applied to the equilibrated matrix $C$ (`0.0` if no jitter was
    /// required).
    #[inline]
    #[must_use]
    pub const fn applied_jitter(&self) -> f64 {
        self.applied_jitter
    }

    /// Exact power-of-two diagonal scaling exponents `e_i` such that $C = D A D$ with
    /// $D = \operatorname{diag}(2^{e_i})$.
    #[inline]
    #[must_use]
    pub fn diag_exponents(&self) -> &[i32] {
        &self.diag_exps
    }

    /// Reference to the underlying Cholesky factorization of the equilibrated matrix $C = D A D$.
    #[inline]
    #[must_use]
    pub const fn equilibrated_factor(&self) -> &Cholesky {
        &self.chol_c
    }

    /// Reconstruct the unscaled lower-triangular Cholesky factor $L_A = D^{-1} L_C$ satisfying
    /// $L_A L_A^\top = A$ (or $A + \text{jitter} \cdot D^{-2}$ if jitter was applied).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] if unscaling overflows or a diagonal
    /// entry rounds to zero.
    pub fn lower_factor(&self) -> Result<Mat<f64>> {
        let n = self.dim();
        let lc = self.chol_c.lower_factor();
        let mut out = Mat::<f64>::try_zeros(n, n)?;
        for j in 0..n {
            for i in j..n {
                let val = scale_by_pow2_exp(lc[(i, j)], -self.diag_exps[i]);
                if !val.is_finite() || (i == j && val <= 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "EquilibratedCholesky::lower_factor entry ({i}, {j}) overflowed or underflowed to non-positive"
                        ),
                    });
                }
                out[(i, j)] = val;
            }
        }
        Ok(out)
    }

    fn solver(&self) -> Solve<'_> {
        Solve {
            factor: self.chol_c.lower_factor(),
            rows: &self.diag_exps,
            cols: &self.diag_exps,
            perm: None,
            limits: &self.limits,
        }
    }

    /// Solve $A x = b$ for a single RHS column vector across extreme scales (`1e-308..1e308`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` has non-finite entries, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation
    /// or range failure.
    pub fn solve(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.dim())?;
        self.solve_into(b, out.as_mut())?;
        Ok(out)
    }

    /// Solve $A x = b$ into `out` with no heap allocations on success.
    /// A nonzero right-hand side whose entire solution rounds to zero is
    /// a range error. Individual entries may round to zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if lengths mismatch, [`Error::NonFiniteInput`] if `b`
    /// has non-finite entries, or [`Error::NumericalInstability`] if the solution overflows
    /// or the entire nonzero solution underflows.
    pub fn solve_into(&self, b: ColRef<'_, f64>, mut out: ColMut<'_, f64>) -> Result<()> {
        let n = self.dim();
        check_dim_eq("EquilibratedCholesky::solve_into rhs length", n, b.len())?;
        check_dim_eq("EquilibratedCholesky::solve_into out length", n, out.len())?;
        validate_finite_slice_named("b", b.as_slice())?;
        self.solver().column(|i| b[i], out.as_mut_slice())
    }

    /// Solve $A X = B$ for multiple RHS columns across extreme scales.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `b.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `b` has non-finite entries, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation
    /// or range failure.
    pub fn solve_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.dim();
        check_dim_eq("EquilibratedCholesky::solve_mat rhs rows", n, b.nrows())?;
        let mut out = Mat::<f64>::try_zeros(n, b.ncols())?;
        let par = auto_gemm_par(n, b.ncols(), n);
        with_tls_workspace(|ws| self.solve_mat_into(b, out.as_mut(), par, ws))?;
        Ok(out)
    }

    /// Solve $A X = B$ into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on incompatible shapes, [`Error::NonFiniteInput`] if
    /// `b` has non-finite entries, or [`Error::AllocationFailed`] /
    /// [`Error::NumericalInstability`] on workspace, scaling or range failure.
    pub fn solve_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let par = par.into();
        let n = self.dim();
        let nrhs = b.ncols();
        check_dim_eq(
            "EquilibratedCholesky::solve_mat_into rhs rows",
            n,
            b.nrows(),
        )?;
        check_dim_eq(
            "EquilibratedCholesky::solve_mat_into out rows",
            n,
            out.nrows(),
        )?;
        check_dim_eq(
            "EquilibratedCholesky::solve_mat_into out cols",
            nrhs,
            out.ncols(),
        )?;
        validate_finite_mat_named("b", b)?;
        if nrhs == 0 {
            return Ok(());
        }

        self.solver().matrix(b, out, par, ws)
    }

    /// Solve the unscaled lower-triangular system $L x = b$ ($L = D^{-1} L_C$) via $L_C x = D b$
    /// without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_lower(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        self.solver().tri_vec_alloc(TriSolveKind::Lower, b)
    }

    /// Solve the unscaled lower-triangular system $L x = b$ ($L = D^{-1} L_C$) into `out` with
    /// zero heap allocations and without materializing $L$. Errors leave `out` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], or
    /// [`Error::NumericalInstability`].
    pub fn solve_lower_into(&self, b: ColRef<'_, f64>, out: ColMut<'_, f64>) -> Result<()> {
        self.solver().tri_column_into(TriSolveKind::Lower, b, out)
    }

    /// Solve the unscaled lower-triangular matrix system $L X = B$ ($L = D^{-1} L_C$) via
    /// $L_C X = D B$ without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_lower_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.solver().tri_mat_alloc(TriSolveKind::Lower, b)
    }

    /// Solve the unscaled lower-triangular matrix system $L X = B$ ($L = D^{-1} L_C$) into `out`
    /// using a reusable [`Workspace`] (`0` heap allocations after warm-up) without materializing
    /// $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_lower_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.solver()
            .tri_matrix_into(TriSolveKind::Lower, b, out, par.into(), ws)
    }

    /// Solve the unscaled transposed lower-triangular system $L^\top x = b$ ($L = D^{-1} L_C$)
    /// via $L_C^\top y = b, \; x = D y$ without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_upper_t(&self, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        self.solver().tri_vec_alloc(TriSolveKind::UpperT, b)
    }

    /// Solve the unscaled transposed lower-triangular system $L^\top x = b$ ($L = D^{-1} L_C$)
    /// into `out` with zero heap allocations and without materializing $L$. Errors leave `out`
    /// unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`], or
    /// [`Error::NumericalInstability`].
    pub fn solve_upper_t_into(&self, b: ColRef<'_, f64>, out: ColMut<'_, f64>) -> Result<()> {
        self.solver().tri_column_into(TriSolveKind::UpperT, b, out)
    }

    /// Solve the unscaled transposed lower-triangular matrix system $L^\top X = B$
    /// ($L = D^{-1} L_C$) via $L_C^\top Y = B, \; X = D Y$ without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_upper_t_mat(&self, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.solver().tri_mat_alloc(TriSolveKind::UpperT, b)
    }

    /// Solve the unscaled transposed lower-triangular matrix system $L^\top X = B$
    /// ($L = D^{-1} L_C$) into `out` using a reusable [`Workspace`] (`0` heap allocations after
    /// warm-up) without materializing $L$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`], [`Error::NonFiniteInput`],
    /// [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_upper_t_mat_into<'exec>(
        &self,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: impl Into<Execution<'exec>>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.solver()
            .tri_matrix_into(TriSolveKind::UpperT, b, out, par.into(), ws)
    }

    /// Exact exponent-compensated log-determinant
    /// $\ln |A| = \ln |C| - 2 (\ln 2) \sum_{i=0}^{n-1} e_i$.
    #[must_use]
    pub fn log_det(&self) -> f64 {
        let lc = self.chol_c.lower_factor();
        let mut acc = ExactAccumulator::new();
        let mut exp_sum: i64 = 0;
        for (i, &ei) in self.diag_exps.iter().enumerate() {
            acc.add(lc[(i, i)].ln());
            exp_sum += i64::from(ei);
        }
        let (hi, lo) = two_prod(-(exp_sum as f64), core::f64::consts::LN_2);
        acc.add(hi);
        acc.add(lo);
        2.0 * acc.finalize()
    }

    /// Compute the bitwise-symmetric inverse $A^{-1} = D C^{-1} D$.
    ///
    /// Guarantees `inv[(i, j)].to_bits() == inv[(j, i)].to_bits()` for all `(i, j)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] on allocation failure or
    /// [`Error::NumericalInstability`] on overflow, loss of an entire inverse column,
    /// or a nonpositive inverse diagonal.
    pub fn inverse(&self) -> Result<Mat<f64>> {
        self.solver().inverse()
    }
}
