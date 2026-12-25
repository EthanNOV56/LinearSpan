//! Reusable weighted orthogonal complement projector ([`IndicatorSubspace`],
//! [`WeightedOrthogonalProjector`]) onto $(\operatorname{span}(E) + \operatorname{span}(X))^{\perp_W}$.
//!
//! Precomputes a $W$-orthonormal basis $Q \in \mathbb{R}^{m \times r}$ spanning
//! $(I - P_{\mathcal{E}}^W) X$ in $O(m k^2)$ time without materializing $[E, X] \in \mathbb{R}^{m \times (B + k)}$,
//! via 106-bit partition-indicator projection and two-pass weighted Modified Gram-Schmidt with
//! relative squared-norm collinearity drop ($\|q_j\|_W^2 \le \tau \|\tilde{x}_j\|_W^2$, default
//! $\tau = 10^{-18}$), then evaluates single-vector and BLAS-3 multi-RHS projections in $O(m r)$
//! time per vector with `0` heap allocations on a pre-sized [`Workspace`].

#![forbid(unsafe_code)]

use linearspan_blas::{
    blas2::gemv_panel_into,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    hadamard_mul_into,
};
use linearspan_core::{
    Col, Error, ExactAccumulator, Mat, MatMut, MatRef, Par, Result, Workspace,
    exact::scaled_triple_sum, two_sum, validate_finite_mat_named, validate_finite_slice_named,
};

use crate::qr_small::validate_tolerance;
use crate::{centered_spectrum_shift, ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};

/// Default relative squared-norm collinearity drop threshold ($\tau = 10^{-18}$).
const DEFAULT_REL_SQ_TOL: f64 = 1e-18;

/// Machine-epsilon squared floor factor ($64 \varepsilon_{\text{mach}}^2$) guarding against
/// amplifying pure rounding residuals when an input column lies in $\operatorname{span}(E)$ up to
/// 1--2 ULPs of binary64 rounding noise.
const NOISE_SQ_FLOOR: f64 = 64.0 * f64::EPSILON * f64::EPSILON;

/// Ordinary binary64 magnitude bounds `[2^-150, 2^150)` keeping every triple product and block
/// reduction normal and well clear of overflow or subnormal rounding.
const SAFE_FIRST_BITS: u64 = (1023 - 150) << 52;
const SAFE_END_BITS: u64 = (1023 + 150) << 52;

/// Weight window `[2^-120, 2^120)` after global power-of-two centering so $w_i q_{i, j} y_i$
/// remains strictly inside normal `f64` across all ordinary `y` vectors.
const SAFE_W_FIRST_BITS: u64 = (1023 - 120) << 52;
const SAFE_W_END_BITS: u64 = (1023 + 120) << 52;

#[inline]
const fn in_safe_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(SAFE_FIRST_BITS) < SAFE_END_BITS - SAFE_FIRST_BITS)
}

#[inline]
const fn in_safe_weight_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    bits.wrapping_sub(SAFE_W_FIRST_BITS) < SAFE_W_END_BITS - SAFE_W_FIRST_BITS
}

#[inline]
fn all_in_safe_range_slice(xs: &[f64]) -> bool {
    xs.iter().fold(true, |ok, &v| ok & in_safe_range(v))
}

fn all_in_safe_range_mat(a: MatRef<'_, f64>) -> bool {
    if a.is_empty() {
        return true;
    }
    if let Some(flat) = a.try_as_col_major_slice() {
        return all_in_safe_range_slice(flat);
    }
    if let Some(flat) = a.try_as_row_major_slice() {
        return all_in_safe_range_slice(flat);
    }
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if !in_safe_range(a[(i, j)]) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn check_mat_bytes(context: &str, a: MatRef<'_, f64>) -> Result<()> {
    a.nrows()
        .checked_mul(a.ncols())
        .and_then(|elems| elems.checked_mul(size_of::<f64>()))
        .ok_or_else(|| Error::InvalidInput {
            detail: format!("{context}: matrix byte count overflows usize"),
        })?;
    Ok(())
}

#[inline]
fn dim_mismatch(context: &str, expected: usize, actual: usize) -> Error {
    Error::DimensionMismatch {
        context: context.to_owned(),
        expected,
        actual,
    }
}

#[inline]
fn add_ws_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .filter(|&sum| sum <= isize::MAX as usize)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Divide double-double `(num_hi + num_lo)` by `(den_hi + den_lo)` (`den_hi > 0`) and round to
/// `f64` with one FMA residual correction step.
#[inline]
fn dd_div_f64(num_hi: f64, num_lo: f64, den_hi: f64, den_lo: f64) -> f64 {
    let q0 = num_hi / den_hi;
    if !q0.is_finite() {
        return q0;
    }
    let r_hi = (-q0).mul_add(den_hi, num_hi);
    let r = (-q0).mul_add(den_lo, r_hi + num_lo);
    q0 + r / den_hi
}

/// Accumulate `val` (or `w * val` when `w_opt` is `Some(w)`) into a compensated `(hi, lo)` pair
/// using branchless Knuth `two_sum` (pure `+`/`-`/`*` so baseline builds vectorize without calling
/// scalar `libm::fma`).
#[inline(always)]
fn dd_acc_opt(hi: &mut f64, lo: &mut f64, w_opt: Option<f64>, val: f64) {
    let p = match w_opt {
        Some(w) => w * val,
        None => val,
    };
    let (s, e) = two_sum(*hi, p);
    *hi = s;
    *lo += e;
}

/// Non-negative squared norm represented as `mant * 2^exp` with `mant == 0.0` or `1.0 <= mant < 2.0`.
#[derive(Clone, Copy, Debug)]
struct ScaledSq {
    mant: f64,
    exp: i64,
}

impl ScaledSq {
    const ZERO: Self = Self { mant: 0.0, exp: 0 };

    #[inline]
    fn from_mant_exp(mant: f64, exp: i32) -> Self {
        if mant <= 0.0 {
            return Self::ZERO;
        }
        let shift = ilog2_floor_pos(mant);
        Self {
            mant: scale_by_pow2_exp(mant, -shift),
            exp: i64::from(exp) + i64::from(shift),
        }
    }

    /// Return `true` iff `self <= factor * ref_sq` (`factor >= 0.0`) with zero underflow/overflow.
    #[inline]
    fn le_scaled(self, factor: f64, ref_sq: Self) -> bool {
        if self.mant == 0.0 || ref_sq.mant == 0.0 {
            return true;
        }
        if factor <= 0.0 {
            return false;
        }
        let f = Self::from_mant_exp(factor, 0);
        let mut prod_m = f.mant * ref_sq.mant;
        let mut prod_e = f.exp + ref_sq.exp;
        if prod_m >= 2.0 {
            prod_m *= 0.5;
            prod_e += 1;
        }
        (self.exp, self.mant) <= (prod_e, prod_m)
    }

    /// Return `(root_mant, half_exp)` with `1.0 <= root_mant < 2.0` such that
    /// $\sqrt{\text{self}} = \text{root\_mant} \cdot 2^{\text{half\_exp}}$.
    #[inline]
    fn sqrt_parts(self) -> (f64, i64) {
        let odd = self.exp.rem_euclid(2);
        let half_exp = self.exp.div_euclid(2);
        let root_mant = scale_by_pow2_exp(self.mant, odd as i32).sqrt();
        let adj = ilog2_floor_pos(root_mant);
        (
            scale_by_pow2_exp(root_mant, -adj),
            half_exp + i64::from(adj),
        )
    }
}

/// Subtract `term_mant * 2^term_exp` from `yi`, scaling by `1/4` near `f64::MAX` so representable
/// differences never suffer intermediate overflow.
#[inline]
fn sub_scaled_value(yi: f64, term_mant: f64, term_exp: i64) -> Result<f64> {
    if term_mant == 0.0 {
        return Ok(yi);
    }
    if term_exp > 1025 {
        return Err(Error::NumericalInstability {
            detail: "WeightedOrthogonalProjector projection term overflowed finite f64 range"
                .to_owned(),
        });
    }
    let res = if term_exp >= 1020 || yi.abs() >= pow2_f64(1020) {
        let t_quarter = scale_by_pow2_exp(term_mant, (term_exp - 2).clamp(-1076, 1024) as i32);
        scale_by_pow2_exp(yi * 0.25 - t_quarter, 2)
    } else {
        let t = scale_by_pow2_exp(term_mant, term_exp.clamp(-1076, 1024) as i32);
        yi - t
    };
    if !res.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "WeightedOrthogonalProjector projection overflowed finite f64 range".to_owned(),
        });
    }
    Ok(res)
}

#[inline]
fn sub_scaled_prod(yi: f64, alpha_mant: f64, alpha_exp: i32, qi: f64) -> Result<f64> {
    if alpha_mant == 0.0 || qi == 0.0 {
        return Ok(yi);
    }
    let eq = ilog2_floor_pos(qi);
    let prod_m = alpha_mant * scale_by_pow2_exp(qi, -eq);
    let net_exp = i64::from(alpha_exp) + i64::from(eq);
    sub_scaled_value(yi, prod_m, net_exp)
}

/// Structured indicator subspace $\mathcal{E} \subseteq \mathbb{R}^m$ projected out ahead of the
/// dense basis columns in [`WeightedOrthogonalProjector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndicatorSubspace<'a> {
    /// Empty indicator subspace ($\mathcal{E} = \{0\}$); projects only onto the $W$-orthogonal
    /// complement of `basis_cols`.
    None,
    /// One-dimensional constant subspace $\mathcal{E} = \operatorname{span}(\mathbf{1}_m)$
    /// (equivalent to a single partition block across all $m$ coordinates).
    Constant,
    /// Piecewise-constant partition indicator subspace $\mathcal{E} = \operatorname{span}(E)$ for
    /// $E \in \{0, 1\}^{m \times B}$, where coordinate $i$ belongs to block
    /// `block_ids[i] < num_blocks`.
    Partition {
        /// Zero-based block index for each coordinate $i \in \{0, \dots, m - 1\}$.
        block_ids: &'a [usize],
        /// Total declared block count $B$ (empty blocks with zero assigned coordinates are allowed
        /// and do not contribute to [`WeightedOrthogonalProjector::indicator_rank`]).
        num_blocks: usize,
    },
}

#[derive(Debug, Clone, Copy)]
struct BlockStat {
    s_hi: f64,
    s_lo: f64,
    den_mant: f64,
    den_exp: i32,
}

#[derive(Debug, Clone)]
enum IndicatorBackend {
    Empty,
    Constant(BlockStat),
    Partition {
        singleton_rows: Vec<usize>,
        block_offsets: Vec<usize>,
        block_rows: Vec<usize>,
        stats: Vec<BlockStat>,
    },
}

impl IndicatorBackend {
    fn block_weight_stats(
        rows: impl Iterator<Item = usize> + Clone,
        count: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<BlockStat> {
        let Some(w) = w_hat else {
            let c = count as f64;
            let e = ilog2_floor_pos(c);
            return Ok(BlockStat {
                s_hi: c,
                s_lo: 0.0,
                den_mant: scale_by_pow2_exp(c, -e),
                den_exp: e,
            });
        };
        if ordinary_weights {
            let (mut s_hi, mut s_lo) = (0.0_f64, 0.0_f64);
            for i in rows {
                let (s, e) = two_sum(s_hi, w[i]);
                s_hi = s;
                s_lo += e;
            }
            let (s_hi, s_lo) = two_sum(s_hi, s_lo);
            let e = ilog2_floor_pos(s_hi);
            return Ok(BlockStat {
                s_hi,
                s_lo,
                den_mant: scale_by_pow2_exp(s_hi, -e) + scale_by_pow2_exp(s_lo, -e),
                den_exp: e,
            });
        }
        let shift = -rows
            .clone()
            .map(|i| ilog2_floor_pos(w[i]))
            .fold(i32::MIN, i32::max);
        let mut acc = ExactAccumulator::new();
        for i in rows.clone() {
            acc.add(scale_by_pow2_exp(w[i], shift));
        }
        let s_hi = acc.try_finalize()?;
        acc.add(-s_hi);
        let s_lo = acc.finalize();
        let (den_mant, den_exp) = scaled_triple_sum(rows.map(|i| [w[i], 1.0, 1.0]))?;
        Ok(BlockStat {
            s_hi,
            s_lo,
            den_mant,
            den_exp,
        })
    }

    #[inline(always)]
    fn apply_rows_2x(
        w_hat: Option<&[f64]>,
        v: &mut [f64],
        len: usize,
        row_at: impl Fn(usize) -> usize,
        st: BlockStat,
    ) {
        let (mut hi, mut lo) = ([0.0_f64; 2], [0.0_f64; 2]);
        let mut k = 0;
        while k + 2 <= len {
            let (r0, r1) = (row_at(k), row_at(k + 1));
            dd_acc_opt(&mut hi[0], &mut lo[0], w_hat.map(|w| w[r0]), v[r0]);
            dd_acc_opt(&mut hi[1], &mut lo[1], w_hat.map(|w| w[r1]), v[r1]);
            k += 2;
        }
        if k < len {
            let r0 = row_at(k);
            dd_acc_opt(&mut hi[0], &mut lo[0], w_hat.map(|w| w[r0]), v[r0]);
        }
        let (nh, eh) = two_sum(hi[0], hi[1]);
        let mu = dd_div_f64(nh, lo[0] + lo[1] + eh, st.s_hi, st.s_lo);
        for idx in 0..len {
            v[row_at(idx)] -= mu;
        }
    }

    #[inline]
    fn apply_slice_fast(&self, w_hat: Option<&[f64]>, v: &mut [f64]) {
        match self {
            Self::Empty => {}
            Self::Constant(st) => Self::apply_rows_2x(w_hat, v, v.len(), |i| i, *st),
            Self::Partition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    v[r] = 0.0;
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_rows_2x(w_hat, v, rows.len(), |k| rows[k], st);
                }
            }
        }
    }

    fn apply_slice(
        &self,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
        v: &mut [f64],
    ) -> Result<()> {
        if ordinary_weights && all_in_safe_range_slice(v) {
            self.apply_slice_fast(w_hat, v);
            return Ok(());
        }
        match self {
            Self::Empty => Ok(()),
            Self::Constant(st) => Self::apply_extreme_rows(v, 0..v.len(), w_hat, *st),
            Self::Partition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    v[r] = 0.0;
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_extreme_rows(v, rows.iter().copied(), w_hat, st)?;
                }
                Ok(())
            }
        }
    }

    #[cold]
    fn extreme_mu(
        vals: impl Iterator<Item = (usize, f64)>,
        w_hat: Option<&[f64]>,
        st: BlockStat,
    ) -> Result<Option<(f64, i64)>> {
        let (nm, ne) = scaled_triple_sum(vals.map(|(i, y)| [w_hat.map_or(1.0, |w| w[i]), y, 1.0]))?;
        Ok((nm != 0.0).then(|| (nm / st.den_mant, i64::from(ne) - i64::from(st.den_exp))))
    }

    #[cold]
    fn apply_extreme_rows(
        v: &mut [f64],
        rows: impl Iterator<Item = usize> + Clone,
        w_hat: Option<&[f64]>,
        st: BlockStat,
    ) -> Result<()> {
        if let Some((mm, me)) = Self::extreme_mu(rows.clone().map(|i| (i, v[i])), w_hat, st)? {
            for i in rows {
                v[i] = sub_scaled_value(v[i], mm, me)?;
            }
        }
        Ok(())
    }

    #[cold]
    fn apply_mat_col_extreme(
        &self,
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
        j: usize,
    ) -> Result<()> {
        let m = mat.nrows();
        match self {
            Self::Empty => Ok(()),
            Self::Constant(st) => {
                if let Some((mm, me)) =
                    Self::extreme_mu((0..m).map(|i| (i, mat[(i, j)])), w_hat, *st)?
                {
                    for i in 0..m {
                        mat[(i, j)] = sub_scaled_value(mat[(i, j)], mm, me)?;
                    }
                }
                Ok(())
            }
            Self::Partition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    mat[(r, j)] = 0.0;
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    if let Some((mm, me)) =
                        Self::extreme_mu(rows.iter().map(|&i| (i, mat[(i, j)])), w_hat, st)?
                    {
                        for &i in rows {
                            mat[(i, j)] = sub_scaled_value(mat[(i, j)], mm, me)?;
                        }
                    }
                }
                Ok(())
            }
        }
    }

    #[inline]
    fn apply_4cols_rows(
        w_hat: Option<&[f64]>,
        cols: [&mut [f64]; 4],
        rows: impl Iterator<Item = usize> + Clone,
        st: BlockStat,
    ) {
        let [c0, c1, c2, c3] = cols;
        let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
        for r in rows.clone() {
            let wr = w_hat.map(|w| w[r]);
            dd_acc_opt(&mut hi[0], &mut lo[0], wr, c0[r]);
            dd_acc_opt(&mut hi[1], &mut lo[1], wr, c1[r]);
            dd_acc_opt(&mut hi[2], &mut lo[2], wr, c2[r]);
            dd_acc_opt(&mut hi[3], &mut lo[3], wr, c3[r]);
        }
        let mu = [0, 1, 2, 3].map(|c| dd_div_f64(hi[c], lo[c], st.s_hi, st.s_lo));
        for r in rows {
            c0[r] -= mu[0];
            c1[r] -= mu[1];
            c2[r] -= mu[2];
            c3[r] -= mu[3];
        }
    }

    fn apply_col_slab_4x(&self, w_hat: Option<&[f64]>, m: usize, slab: &mut [f64]) {
        let (c0, rest) = slab.split_at_mut(m);
        let (c1, rest) = rest.split_at_mut(m);
        let (c2, c3) = rest.split_at_mut(m);
        match self {
            Self::Empty => {}
            Self::Constant(st) => Self::apply_4cols_rows(w_hat, [c0, c1, c2, c3], 0..m, *st),
            Self::Partition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r in singleton_rows {
                    (c0[r], c1[r], c2[r], c3[r]) = (0.0, 0.0, 0.0, 0.0);
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_4cols_rows(w_hat, [c0, c1, c2, c3], rows.iter().copied(), st);
                }
            }
        }
    }

    fn apply_mat_rows_4x(
        w_hat: Option<&[f64]>,
        mat: &mut MatMut<'_, f64>,
        rows: impl Iterator<Item = usize> + Clone,
        st: BlockStat,
    ) {
        let ncols = mat.ncols();
        let mut j0 = 0;
        while j0 < ncols {
            let kb = (ncols - j0).min(4);
            let (mut hi, mut lo) = ([0.0_f64; 4], [0.0_f64; 4]);
            for r_idx in rows.clone() {
                let wr = w_hat.map(|w| w[r_idx]);
                for c in 0..kb {
                    dd_acc_opt(&mut hi[c], &mut lo[c], wr, mat[(r_idx, j0 + c)]);
                }
            }
            let mu = [0, 1, 2, 3].map(|c| {
                if c < kb {
                    dd_div_f64(hi[c], lo[c], st.s_hi, st.s_lo)
                } else {
                    0.0
                }
            });
            for r_idx in rows.clone() {
                for (c, &muc) in mu[..kb].iter().enumerate() {
                    mat[(r_idx, j0 + c)] -= muc;
                }
            }
            j0 += kb;
        }
    }

    fn apply_mat_ordinary(&self, w_hat: Option<&[f64]>, mut mat: MatMut<'_, f64>) -> Result<()> {
        let (m, ncols) = mat.shape();
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        if let Some(flat) = mat.reborrow_mut().try_as_col_major_slice_mut() {
            let mut slabs = flat.chunks_exact_mut(4 * m);
            for slab in slabs.by_ref() {
                self.apply_col_slab_4x(w_hat, m, slab);
            }
            for col in slabs.into_remainder().chunks_exact_mut(m) {
                self.apply_slice_fast(w_hat, col);
            }
            return Ok(());
        }
        match self {
            Self::Empty => Ok(()),
            Self::Constant(st) => {
                Self::apply_mat_rows_4x(w_hat, &mut mat, 0..m, *st);
                Ok(())
            }
            Self::Partition {
                singleton_rows,
                block_offsets,
                block_rows,
                stats,
            } => {
                for &r_idx in singleton_rows {
                    for j in 0..ncols {
                        mat[(r_idx, j)] = 0.0;
                    }
                }
                for (b, &st) in stats.iter().enumerate() {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    Self::apply_mat_rows_4x(w_hat, &mut mat, rows.iter().copied(), st);
                }
                Ok(())
            }
        }
    }
}

/// Compute $\|v\|_{\hat{W}}^2$ as an overflow- and underflow-free [`ScaledSq`].
fn weighted_norm_sq(w_hat: Option<&[f64]>, ordinary_weights: bool, v: &[f64]) -> Result<ScaledSq> {
    let max_abs = v.iter().fold(0.0_f64, |m, &vi| m.max(vi.abs()));
    if max_abs == 0.0 {
        return Ok(ScaledSq::ZERO);
    }
    if ordinary_weights && (pow2_f64(-400)..pow2_f64(400)).contains(&max_abs) {
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        for (i, &vi) in v.iter().enumerate() {
            let (s, e) = two_sum(sum, w_hat.map_or(1.0, |w| w[i]) * (vi * vi));
            sum = s;
            comp += e;
        }
        let total = sum + comp;
        if total > pow2_f64(-900) && total.is_finite() {
            return Ok(ScaledSq::from_mant_exp(total, 0));
        }
    }
    let (mant, exp) = scaled_triple_sum(
        v.iter()
            .enumerate()
            .map(|(i, &vi)| [w_hat.map_or(1.0, |w| w[i]), vi, vi]),
    )?;
    Ok(ScaledSq::from_mant_exp(mant, exp))
}

/// Reusable weighted orthogonal complement projector onto
/// $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ under the diagonal inner product
/// $\langle u, v \rangle_W = \sum_{i=0}^{m-1} w_i u_i v_i$ ($w_i > 0$, or $W = I_m$ when
/// unweighted).
///
/// Precomputes the active block-indicator weights and a $W$-orthonormal basis
/// $Q \in \mathbb{R}^{m \times r}$ for $\operatorname{span}((I - P_{\mathcal{E}}^W) X)$ once in
/// $O(m k^2)$ time without materializing an expanded $m \times (B + k)$ matrix, then evaluates
/// single-vector ([`Self::project_in_place`]) and BLAS-3 multi-RHS ([`Self::project_mat_into`])
/// projections in $O(m r)$ time per vector with strictly `0` heap allocations on a pre-sized
/// [`Workspace`].
///
/// # Examples
///
/// ```
/// use linearspan_core::{MatRef, Workspace};
/// use linearspan_dense::{IndicatorSubspace, WeightedOrthogonalProjector};
///
/// let block_ids = [0_usize, 0, 1, 1, 1];
/// let weights = [1.0, 2.0, 1.0, 1.0, 2.0];
/// let basis = MatRef::from_col_major_slice(&[1.0, -1.0, 0.0, 1.0, -1.0], 5, 1)?;
/// let proj = WeightedOrthogonalProjector::build(
///     5,
///     IndicatorSubspace::Partition {
///         block_ids: &block_ids,
///         num_blocks: 2,
///     },
///     Some(&weights),
///     basis,
///     None,
/// )?;
/// assert_eq!(proj.indicator_rank(), 2);
/// assert_eq!(proj.basis_rank(), 1);
/// assert_eq!(proj.complement_dim(), 2);
///
/// let y = [3.0, 5.0, -1.0, 2.0, 4.0];
/// let y_perp = proj.project(&y)?;
/// let mut y_ip = y;
/// let mut ws = Workspace::with_capacity_bytes(proj.workspace_bytes())?;
/// proj.project_in_place(&mut y_ip, &mut ws)?;
/// assert_eq!(y_perp.as_slice(), &y_ip);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct WeightedOrthogonalProjector {
    dim: usize,
    indicator_rank: usize,
    basis_rank: usize,
    ws_bytes: usize,
    indicator: IndicatorBackend,
    w_hat: Option<Vec<f64>>,
    ordinary_weights: bool,
    ordinary_q: bool,
    /// Column-major `dim x basis_rank` matrix $Q$ satisfying $Q^\top \hat{W} Q = I_r$ and
    /// $Q \perp_{\hat{W}} \mathcal{E}$.
    q_mat: Mat<f64>,
    /// Pre-weighted column-major `dim x basis_rank` matrix $Q_W = \hat{W} Q$ when `w_hat` is
    /// `Some` and `ordinary_q` holds (`None` when unweighted, where $Q_W = Q$).
    qw_mat: Option<Mat<f64>>,
}

impl WeightedOrthogonalProjector {
    /// Build a reusable weighted orthogonal complement projector for ambient dimension `dim` ($m$),
    /// optional indicator subspace `indicator`, optional strictly positive weights `weights`
    /// ($w_i > 0$), dense basis columns `basis_cols` ($m \times k$), and optional relative
    /// squared-norm collinearity drop threshold `tol` ($\tau \ge 0$, defaulting to $10^{-18}$).
    ///
    /// Columns whose post-orthogonalization squared weighted norm satisfies
    /// $\|q_j\|_W^2 \le \tau \|\tilde{x}_j\|_W^2$ (or $\|\tilde{x}_j\|_W^2 == 0$) are dropped.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::DimensionMismatch`] if `basis_cols.nrows() != dim`, `weights` has length
    ///   `!= dim`, or `IndicatorSubspace::Partition` has `block_ids.len() != dim`,
    /// - [`Error::NonFiniteInput`] if `weights`, `basis_cols`, or `tol` contains `NaN` or infinite
    ///   values,
    /// - [`Error::InvalidInput`] if any `weights[i] <= 0.0`, `tol < 0.0`, any
    ///   `block_ids[i] >= num_blocks`, or `basis_cols` byte size overflows `usize`,
    /// - [`Error::AllocationFailed`] or [`Error::NumericalInstability`] on allocation or extreme
    ///   numerical range failure.
    pub fn build(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        weights: Option<&[f64]>,
        basis_cols: MatRef<'_, f64>,
        tol: Option<f64>,
    ) -> Result<Self> {
        check_mat_bytes("WeightedOrthogonalProjector::build basis_cols", basis_cols)?;
        if basis_cols.nrows() != dim {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::build basis_cols.nrows",
                dim,
                basis_cols.nrows(),
            ));
        }
        if let IndicatorSubspace::Partition {
            block_ids,
            num_blocks,
        } = indicator
        {
            if block_ids.len() != dim {
                return Err(dim_mismatch(
                    "WeightedOrthogonalProjector::build block_ids length",
                    dim,
                    block_ids.len(),
                ));
            }
            for (i, &bid) in block_ids.iter().enumerate() {
                if bid >= num_blocks {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "WeightedOrthogonalProjector::build block_ids[{i}] = {bid} out of range for num_blocks = {num_blocks}"
                        ),
                    });
                }
            }
        }
        if let Some(w) = weights {
            if w.len() != dim {
                return Err(dim_mismatch(
                    "WeightedOrthogonalProjector::build weights length",
                    dim,
                    w.len(),
                ));
            }
            validate_finite_slice_named("weights", w)?;
            for (i, &wi) in w.iter().enumerate() {
                if wi <= 0.0 {
                    return Err(Error::InvalidInput {
                        detail: format!(
                            "WeightedOrthogonalProjector::build requires strictly positive weights, got {wi} at index {i}"
                        ),
                    });
                }
            }
        }
        validate_finite_mat_named("basis_cols", basis_cols)?;
        let tau = match tol {
            Some(t) => {
                validate_tolerance("tol", t)?;
                t
            }
            None => DEFAULT_REL_SQ_TOL,
        };

        if dim == 0 {
            return Self::empty_basis(0, 0, IndicatorBackend::Empty, None, true);
        }

        // Losslessly center weight exponents by a global power of two (P_S^W is invariant under
        // positive scalar multiples of W).
        let (w_hat, ordinary_weights) = if let Some(w) = weights {
            let (mut min_e, mut max_e) = (i32::MAX, i32::MIN);
            for &wi in w {
                let e = ilog2_floor_pos(wi);
                (min_e, max_e) = (min_e.min(e), max_e.max(e));
            }
            let w_shift = centered_spectrum_shift(min_e, max_e);
            let mut scaled_w = Vec::with_capacity(dim);
            let mut ord = true;
            for &wi in w {
                let sw = scale_by_pow2_exp(wi, w_shift);
                ord &= in_safe_weight_range(sw);
                scaled_w.push(sw);
            }
            (Some(scaled_w), ord)
        } else {
            (None, true)
        };

        let (ind_backend, indicator_rank) =
            Self::build_indicator_backend(dim, indicator, w_hat.as_deref(), ordinary_weights)?;

        let k = basis_cols.ncols();
        let max_basis_rank = (dim - indicator_rank).min(k);
        if max_basis_rank == 0 || tau >= 1.0 {
            return Self::empty_basis(dim, indicator_rank, ind_backend, w_hat, ordinary_weights);
        }

        let init_cap_cols = max_basis_rank.min(32);
        let mut cols_q: Vec<f64> = Vec::with_capacity(dim * init_cap_cols);
        let mut cols_qw: Vec<f64> = if w_hat.is_some() && ordinary_weights {
            Vec::with_capacity(dim * init_cap_cols)
        } else {
            Vec::new()
        };
        let mut cols_safe = ordinary_weights;
        let mut v = vec![0.0_f64; dim];
        let mut coeff = vec![0.0_f64; max_basis_rank];
        let mut kept_rank = 0_usize;

        for j in 0..k {
            if kept_rank == max_basis_rank {
                break;
            }
            // Extract column j and losslessly center its binary exponent range.
            let mut min_e = i32::MAX;
            let mut max_e = i32::MIN;
            for (i, slot) in v.iter_mut().enumerate() {
                let xij = basis_cols[(i, j)];
                *slot = xij;
                if xij != 0.0 {
                    let e = ilog2_floor_pos(xij);
                    min_e = min_e.min(e);
                    max_e = max_e.max(e);
                }
            }
            if min_e > max_e {
                continue;
            }
            let col_shift = centered_spectrum_shift(min_e, max_e);
            if col_shift != 0 {
                for slot in &mut v {
                    *slot = scale_by_pow2_exp(*slot, col_shift);
                }
            }

            let orig_sq = weighted_norm_sq(w_hat.as_deref(), ordinary_weights, &v)?;
            if orig_sq.mant == 0.0 {
                continue;
            }

            // Step A: 106-bit weighted block-indicator projection onto span(E)^{\perp_W}.
            // Because active partition blocks have disjoint supports, (I - P_E^W) is a direct sum
            // of independent rank-one projectors; a single 106-bit Dot2 pass rounds each block mean
            // once without dumping large-coordinate rounding quantization onto small coordinates.
            ind_backend.apply_slice(w_hat.as_deref(), ordinary_weights, &mut v)?;

            let tilde_sq = weighted_norm_sq(w_hat.as_deref(), ordinary_weights, &v)?;
            if tilde_sq.mant == 0.0 {
                continue;
            }
            let noise_tol = tau.min(NOISE_SQ_FLOOR);
            if tau > 0.0 && tilde_sq.le_scaled(noise_tol, orig_sq) {
                continue;
            }

            // Step B: Two-pass weighted panel orthogonalization against orthonormal Q_{:, 0..r}
            // (Giraud-Langou-Rozloznik two-pass Gram-Schmidt via runtime-SIMD BLAS-2 gemv_panel)
            // with extreme-scale exact fallback and post-orthogonalization block polish.
            if kept_rank > 0 {
                for _pass in 0..2 {
                    if cols_safe && all_in_safe_range_slice(&v) {
                        let q_p = MatRef::from_col_major_slice(&cols_q, dim, kept_rank)?;
                        let qw_p = if w_hat.is_some() {
                            MatRef::from_col_major_slice(&cols_qw, dim, kept_rank)?
                        } else {
                            q_p
                        };
                        let c = &mut coeff[..kept_rank];
                        gemv_panel_into(0.0, c, 1.0, qw_p.transpose(), &v)?;
                        gemv_panel_into(1.0, &mut v, -1.0, q_p, c)?;
                    } else {
                        for l in 0..kept_rank {
                            let q_l = &cols_q[l * dim..(l + 1) * dim];
                            let (am, ae) =
                                scaled_triple_sum((0..dim).map(|i| {
                                    [w_hat.as_deref().map_or(1.0, |w| w[i]), q_l[i], v[i]]
                                }))?;
                            if am != 0.0 {
                                for (vi, &qi) in v.iter_mut().zip(q_l.iter()) {
                                    *vi = sub_scaled_prod(*vi, am, ae, qi)?;
                                }
                            }
                        }
                    }
                }
                ind_backend.apply_slice(w_hat.as_deref(), ordinary_weights, &mut v)?;
            }

            let q_sq = weighted_norm_sq(w_hat.as_deref(), ordinary_weights, &v)?;
            if q_sq.mant == 0.0
                || q_sq.le_scaled(tau, tilde_sq)
                || (tau > 0.0 && q_sq.le_scaled(noise_tol, orig_sq))
            {
                continue;
            }

            // Normalize q_j to unit W-norm.
            let (root_mant, half_exp) = q_sq.sqrt_parts();
            let fast_div = (-400..=400).contains(&half_exp) && all_in_safe_range_slice(&v);
            let inv_norm = if fast_div {
                1.0 / scale_by_pow2_exp(root_mant, half_exp as i32)
            } else {
                1.0
            };

            let mut q_col_safe = cols_safe;
            for slot in &mut v {
                let qi = if fast_div {
                    *slot * inv_norm
                } else if *slot == 0.0 {
                    0.0
                } else {
                    let ev = ilog2_floor_pos(*slot);
                    let q = scale_by_pow2_exp(*slot, -ev) / root_mant;
                    let net = (i64::from(ev) - half_exp).clamp(-1076, 1024) as i32;
                    scale_by_pow2_exp(q, net)
                };
                if !qi.is_finite() || (qi == 0.0 && *slot != 0.0) {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "WeightedOrthogonalProjector::build normalized basis column {j} outside representable f64 range"
                        ),
                    });
                }
                q_col_safe &= in_safe_range(qi);
                *slot = qi;
            }

            Self::reserve_col(&mut cols_q, dim)?;
            cols_q.extend_from_slice(&v);

            if let Some(w) = w_hat.as_deref() {
                if q_col_safe {
                    Self::reserve_col(&mut cols_qw, dim)?;
                    let start = cols_qw.len();
                    cols_qw.resize(start + dim, 0.0);
                    hadamard_mul_into(&mut cols_qw[start..start + dim], w, &v)?;
                    q_col_safe &= all_in_safe_range_slice(&cols_qw[start..start + dim]);
                    if !q_col_safe {
                        cols_qw.clear();
                    }
                } else {
                    cols_qw.clear();
                }
            }
            cols_safe = q_col_safe;
            kept_rank += 1;
        }

        let basis_rank = kept_rank;
        let complement_dim = dim - (indicator_rank + basis_rank);
        let q_mat = Mat::from_col_major_vec(cols_q, dim, basis_rank)?;
        let qw_mat = if w_hat.is_some() && cols_safe && basis_rank > 0 {
            Some(Mat::from_col_major_vec(cols_qw, dim, basis_rank)?)
        } else {
            None
        };
        let ws_bytes = if basis_rank == 0 || complement_dim == 0 || !cols_safe {
            0
        } else {
            Workspace::bytes_for::<f64>(basis_rank)?
        };

        Ok(Self {
            dim,
            indicator_rank,
            basis_rank,
            ws_bytes,
            indicator: ind_backend,
            w_hat,
            ordinary_weights,
            ordinary_q: cols_safe,
            q_mat,
            qw_mat,
        })
    }

    fn empty_basis(
        dim: usize,
        indicator_rank: usize,
        indicator: IndicatorBackend,
        w_hat: Option<Vec<f64>>,
        ordinary_weights: bool,
    ) -> Result<Self> {
        Ok(Self {
            dim,
            indicator_rank,
            basis_rank: 0,
            ws_bytes: 0,
            indicator,
            w_hat,
            ordinary_weights,
            ordinary_q: ordinary_weights,
            q_mat: Mat::try_zeros(dim, 0)?,
            qw_mat: None,
        })
    }

    #[inline]
    fn reserve_col(buf: &mut Vec<f64>, dim: usize) -> Result<()> {
        buf.try_reserve(dim).map_err(|_| Error::AllocationFailed {
            bytes: (buf.len() + dim).saturating_mul(size_of::<f64>()),
            align: align_of::<f64>(),
        })
    }

    fn build_constant_backend(
        dim: usize,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(IndicatorBackend, usize)> {
        if dim == 1 {
            return Ok((
                IndicatorBackend::Partition {
                    singleton_rows: vec![0],
                    block_offsets: vec![0],
                    block_rows: Vec::new(),
                    stats: Vec::new(),
                },
                1,
            ));
        }
        let st = IndicatorBackend::block_weight_stats(0..dim, dim, w_hat, ordinary_weights)?;
        Ok((IndicatorBackend::Constant(st), 1))
    }

    fn build_indicator_backend(
        dim: usize,
        indicator: IndicatorSubspace<'_>,
        w_hat: Option<&[f64]>,
        ordinary_weights: bool,
    ) -> Result<(IndicatorBackend, usize)> {
        debug_assert!(dim > 0);
        match indicator {
            IndicatorSubspace::None => Ok((IndicatorBackend::Empty, 0)),
            IndicatorSubspace::Constant => {
                Self::build_constant_backend(dim, w_hat, ordinary_weights)
            }
            IndicatorSubspace::Partition {
                block_ids,
                num_blocks,
            } => {
                let mut singleton_rows = Vec::new();
                let mut block_offsets = Vec::new();
                let mut block_rows = Vec::new();
                let mut active_blocks = 0_usize;

                if num_blocks <= dim.saturating_mul(4).max(1024) {
                    let mut counts = vec![0_usize; num_blocks];
                    for &bid in block_ids {
                        counts[bid] += 1;
                    }
                    let mut multi_id = vec![usize::MAX; num_blocks];
                    let mut num_multi = 0_usize;
                    block_offsets.push(0);
                    for (b, &c) in counts.iter().enumerate() {
                        if c > 0 {
                            active_blocks += 1;
                            if c >= 2 {
                                multi_id[b] = num_multi;
                                num_multi += 1;
                                block_offsets.push(block_offsets[num_multi - 1] + c);
                            }
                        }
                    }
                    let total_multi_rows = *block_offsets.last().unwrap_or(&0);
                    singleton_rows.reserve(dim - total_multi_rows);
                    block_rows.resize(total_multi_rows, 0);
                    let mut cursor = block_offsets[..num_multi].to_vec();
                    for (row, &bid) in block_ids.iter().enumerate() {
                        let mb = multi_id[bid];
                        if mb == usize::MAX {
                            singleton_rows.push(row);
                        } else {
                            block_rows[cursor[mb]] = row;
                            cursor[mb] += 1;
                        }
                    }
                } else {
                    let mut pairs: Vec<(usize, usize)> = block_ids
                        .iter()
                        .copied()
                        .enumerate()
                        .map(|(i, b)| (b, i))
                        .collect();
                    pairs.sort_by_key(|&(b, _)| b);
                    block_offsets.push(0);
                    let mut start = 0;
                    while start < pairs.len() {
                        let b = pairs[start].0;
                        let mut end = start + 1;
                        while end < pairs.len() && pairs[end].0 == b {
                            end += 1;
                        }
                        active_blocks += 1;
                        if end - start == 1 {
                            singleton_rows.push(pairs[start].1);
                        } else {
                            block_rows.extend(pairs[start..end].iter().map(|&(_, r)| r));
                            block_offsets.push(block_rows.len());
                        }
                        start = end;
                    }
                    singleton_rows.sort_unstable();
                }

                if active_blocks == 1 && singleton_rows.is_empty() {
                    return Self::build_constant_backend(dim, w_hat, ordinary_weights);
                }

                let num_multi = block_offsets.len().saturating_sub(1);
                let mut stats = Vec::with_capacity(num_multi);
                for b in 0..num_multi {
                    let rows = &block_rows[block_offsets[b]..block_offsets[b + 1]];
                    stats.push(IndicatorBackend::block_weight_stats(
                        rows.iter().copied(),
                        rows.len(),
                        w_hat,
                        ordinary_weights,
                    )?);
                }

                Ok((
                    IndicatorBackend::Partition {
                        singleton_rows,
                        block_offsets,
                        block_rows,
                        stats,
                    },
                    active_blocks,
                ))
            }
        }
    }

    /// Ambient vector space dimension $m$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Active non-empty indicator subspace dimension $B_{\text{active}}$.
    #[inline]
    #[must_use]
    pub const fn indicator_rank(&self) -> usize {
        self.indicator_rank
    }

    /// Number of $W$-orthonormal basis columns $r \le k$ retained in $\mathcal{E}^{\perp_W}$.
    #[inline]
    #[must_use]
    pub const fn basis_rank(&self) -> usize {
        self.basis_rank
    }

    /// Total projected subspace dimension $B_{\text{active}} + r \le m$.
    #[inline]
    #[must_use]
    pub const fn subspace_rank(&self) -> usize {
        self.indicator_rank + self.basis_rank
    }

    /// Dimension of the $W$-orthogonal complement $m - (B_{\text{active}} + r)$.
    #[inline]
    #[must_use]
    pub const fn complement_dim(&self) -> usize {
        self.dim - (self.indicator_rank + self.basis_rank)
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::project_in_place`]
    /// ($O(r)$ scratch space; `0` when `basis_rank == 0` or `complement_dim == 0`).
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.ws_bytes
    }

    /// Required 64-byte aligned [`Workspace`] capacity in bytes for [`Self::project_mat_into`] on
    /// an $m \times \text{ncols}$ target matrix ($O(r \cdot \text{ncols})$ plus bounded BLAS-3 tile
    /// packing scratch; `0` when $m == 0$, $\text{ncols} == 0$, `basis_rank == 0`, or
    /// `complement_dim == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `basis_rank * ncols` overflows addressable
    /// [`Workspace`] limits.
    pub fn project_mat_workspace_bytes(&self, ncols: usize) -> Result<usize> {
        let m = self.dim;
        let r = self.basis_rank;
        if m == 0 || ncols == 0 || r == 0 || self.complement_dim() == 0 || !self.ordinary_q {
            return Ok(0);
        }
        let rn = r.checked_mul(ncols).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let coeff_bytes = Workspace::bytes_for::<f64>(rn)?;
        let g_max = gemm_workspace_bytes(r, ncols, m, Par::Seq)?.max(gemm_workspace_bytes(
            m,
            ncols,
            r,
            Par::Seq,
        )?);
        add_ws_bytes(coeff_bytes, g_max)
    }

    /// Project `y` onto the $W$-orthogonal complement $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$,
    /// returning a newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or numerical
    /// range failure.
    pub fn project(&self, y: &[f64]) -> Result<Col<f64>> {
        let m = self.dim;
        if y.len() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project y length",
                m,
                y.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        let mut out = Col::<f64>::try_zeros(m)?;
        out.as_mut_slice().copy_from_slice(y);
        let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
        self.project_validated_in_place(out.as_mut_slice(), &mut ws)?;
        Ok(out)
    }

    /// Project `y` **in place** onto $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$ in
    /// $O(m r)$ time, performing strictly `0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes.
    ///
    /// Validates length, finiteness, and workspace capacity before mutating `y`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve [`Self::workspace_bytes`] bytes, or
    /// [`Error::NumericalInstability`] if the projected output overflows finite `f64`.
    pub fn project_in_place(&self, y: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let m = self.dim;
        if y.len() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_in_place y length",
                m,
                y.len(),
            ));
        }
        validate_finite_slice_named("y", y)?;
        self.project_validated_in_place(y, ws)
    }

    fn project_validated_in_place(&self, y: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let m = self.dim;
        if m == 0 {
            return Ok(());
        }
        if self.complement_dim() == 0 {
            y.fill(0.0);
            return Ok(());
        }
        let r = self.basis_rank;
        let frame = ws.try_scope(self.ws_bytes)?;
        if r == 0 {
            self.indicator
                .apply_slice(self.w_hat.as_deref(), self.ordinary_weights, y)?;
            return Self::check_finite_slice(y);
        }

        if self.ordinary_q && all_in_safe_range_slice(y) {
            let (coeff, _) = frame.try_alloc::<f64>(r)?;
            return self.project_slice_ordinary_with_coeff(y, coeff);
        }

        self.project_slice_extreme(y)
    }

    fn project_slice_ordinary_with_coeff(&self, y: &mut [f64], coeff: &mut [f64]) -> Result<()> {
        let q_ref = self.q_mat.as_ref();
        let qw_ref = self.qw_mat.as_ref().map_or(q_ref, Mat::as_ref);
        self.indicator.apply_slice_fast(self.w_hat.as_deref(), y);
        for _pass in 0..2 {
            gemv_panel_into(0.0, coeff, 1.0, qw_ref.transpose(), y)?;
            gemv_panel_into(1.0, y, -1.0, q_ref, coeff)?;
        }
        Self::check_finite_slice(y)
    }

    #[cold]
    fn project_slice_extreme(&self, y: &mut [f64]) -> Result<()> {
        let m = self.dim;
        let r = self.basis_rank;
        let q_flat = self.q_mat.as_ref().as_storage_slice();
        self.indicator
            .apply_slice(self.w_hat.as_deref(), self.ordinary_weights, y)?;
        for _pass in 0..2 {
            for l in 0..r {
                let q_l = &q_flat[l * m..(l + 1) * m];
                let (am, ae) = scaled_triple_sum(
                    (0..m).map(|i| [self.w_hat.as_deref().map_or(1.0, |w| w[i]), q_l[i], y[i]]),
                )?;
                if am != 0.0 {
                    for (yi, &qi) in y.iter_mut().zip(q_l.iter()) {
                        *yi = sub_scaled_prod(*yi, am, ae, qi)?;
                    }
                }
            }
        }
        Self::check_finite_slice(y)
    }

    #[inline]
    fn check_finite_slice(y: &[f64]) -> Result<()> {
        if y.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(Error::NumericalInstability {
                detail: "WeightedOrthogonalProjector projection overflowed finite f64 range"
                    .to_owned(),
            })
        }
    }

    /// Project every column of an $m \times \text{ncols}$ matrix `y` onto
    /// $(\mathcal{E} + \operatorname{span}(X))^{\perp_W}$, returning a newly allocated 64-byte
    /// aligned column-major [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.nrows() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite values,
    /// [`Error::InvalidInput`] on matrix byte-size overflow, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation or overflow
    /// failure.
    pub fn project_mat(&self, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let m = self.dim;
        if y.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat y rows",
                m,
                y.nrows(),
            ));
        }
        check_mat_bytes("WeightedOrthogonalProjector::project_mat y", y)?;
        validate_finite_mat_named("y", y)?;
        let ncols = y.ncols();
        let mut out = Mat::<f64>::try_zeros(m, ncols)?;
        let mut ws = Workspace::with_capacity_bytes(self.project_mat_workspace_bytes(ncols)?)?;
        self.project_mat_into(y, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Project every column of `y` into `out` using BLAS-3 matrix products, performing strictly
    /// `0` heap allocations once `ws` holds at least
    /// [`Self::project_mat_workspace_bytes`]`(y.ncols())` bytes.
    ///
    /// Pre-existing entries in `out` (including `NaN` values in uninitialized buffers) are
    /// overwritten without being read. Shape, finiteness, and workspace capacity errors leave
    /// `out` unmodified.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `y.nrows() != self.dim()` or
    /// `out.shape() != y.shape()`, [`Error::NonFiniteInput`] if `y` contains `NaN` or infinite
    /// values, [`Error::InvalidInput`] on logical byte-size overflow,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if the projected output overflows finite `f64`.
    pub fn project_mat_into(
        &self,
        y: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let m = self.dim;
        let ncols = y.ncols();
        if y.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_into y rows",
                m,
                y.nrows(),
            ));
        }
        if out.nrows() != m {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_into out rows",
                m,
                out.nrows(),
            ));
        }
        if out.ncols() != ncols {
            return Err(dim_mismatch(
                "WeightedOrthogonalProjector::project_mat_into out cols",
                ncols,
                out.ncols(),
            ));
        }
        check_mat_bytes("WeightedOrthogonalProjector::project_mat_into y", y)?;
        validate_finite_mat_named("y", y)?;
        if m == 0 || ncols == 0 {
            return Ok(());
        }
        if self.complement_dim() == 0 {
            out.fill(0.0);
            return Ok(());
        }

        let r = self.basis_rank;
        let needed = self.project_mat_workspace_bytes(ncols)?;
        let frame = ws.try_scope(needed)?;

        if r == 0 && self.ordinary_weights && all_in_safe_range_mat(y) {
            out.copy_from(y)?;
            self.indicator
                .apply_mat_ordinary(self.w_hat.as_deref(), out.reborrow_mut())?;
            return Self::check_finite_mat(out.as_ref());
        }

        if r > 0 && self.ordinary_q && all_in_safe_range_mat(y) {
            out.copy_from(y)?;
            let (coeff_buf, mut gf) = frame.try_alloc::<f64>(r * ncols)?;
            let mut coeff_mat = MatMut::from_col_major_slice_mut(coeff_buf, r, ncols)?;
            let q_ref = self.q_mat.as_ref();
            let qw_ref = self.qw_mat.as_ref().map_or(q_ref, Mat::as_ref);
            self.indicator
                .apply_mat_ordinary(self.w_hat.as_deref(), out.reborrow_mut())?;
            for _pass in 0..2 {
                gemm_into_with_frame(
                    0.0,
                    coeff_mat.reborrow_mut(),
                    1.0,
                    qw_ref.transpose(),
                    out.as_ref(),
                    Par::Seq,
                    gf.reborrow(),
                )?;
                gemm_into_with_frame(
                    1.0,
                    out.reborrow_mut(),
                    -1.0,
                    q_ref,
                    coeff_mat.as_ref(),
                    Par::Seq,
                    gf.reborrow(),
                )?;
            }
            return Self::check_finite_mat(out.as_ref());
        }

        // Extreme-scale fallback: project column-by-column using zero heap allocations.
        self.project_mat_extreme_fallback(y, out)
    }

    #[cold]
    fn project_mat_extreme_fallback(
        &self,
        y: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
    ) -> Result<()> {
        let m = self.dim;
        let ncols = y.ncols();
        out.copy_from(y)?;
        if out.is_col_major() {
            for j in 0..ncols {
                if let Some(col) = out.reborrow_mut().col_slice_mut(0, j, m) {
                    self.project_slice_extreme(col)?;
                }
            }
            return Ok(());
        }
        let r = self.basis_rank;
        let q_flat = self.q_mat.as_ref().as_storage_slice();
        for j in 0..ncols {
            self.indicator
                .apply_mat_col_extreme(self.w_hat.as_deref(), &mut out, j)?;
            for _pass in 0..2 {
                for l in 0..r {
                    let q_l = &q_flat[l * m..(l + 1) * m];
                    let (am, ae) = scaled_triple_sum((0..m).map(|i| {
                        [
                            self.w_hat.as_deref().map_or(1.0, |w| w[i]),
                            q_l[i],
                            out[(i, j)],
                        ]
                    }))?;
                    if am != 0.0 {
                        for (i, &qi) in q_l.iter().enumerate() {
                            out[(i, j)] = sub_scaled_prod(out[(i, j)], am, ae, qi)?;
                        }
                    }
                }
            }
        }
        Self::check_finite_mat(out.as_ref())
    }

    #[inline]
    fn check_finite_mat(out: MatRef<'_, f64>) -> Result<()> {
        validate_finite_mat_named("out", out).map_err(|_| Error::NumericalInstability {
            detail: "WeightedOrthogonalProjector::project_mat_into overflowed finite f64 range"
                .to_owned(),
        })
    }
}
