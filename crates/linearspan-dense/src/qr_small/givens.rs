//! Caller-owned upper-triangular Givens QR row updates, associative triangular merges,
//! exact power-of-two upper-column scaling, and owned incremental state ([`GivensQrState`]).

use linearspan_blas::blas1::with_fma;
use linearspan_blas::givens::apply_givens_pair;
use linearspan_blas::{givens_rotation, trsv_upper_in_place};
use linearspan_core::{
    Col, ColMut, ColRef, Error, MatMut, MatRef, Result, validate_finite_slice_named,
};

use super::validate_tolerance;
use crate::equilibration::scaling_lost_bits;
use crate::{pow2_f64, scale_by_pow2_exp};

/// Peak-entry threshold below which orthogonal Givens reductions of `[R; row]` or `[dst; src]`
/// cannot overflow `f64::MAX` (`sqrt(2 * k) * 2^990 << 2^1024` for every addressable `k`).
const OVERFLOW_GUARD: f64 = pow2_f64(990);

/// Exact inverse of [`OVERFLOW_GUARD`] (`2^-990`) for overflow-free pre-checks of extreme column norms.
const INV_OVERFLOW_GUARD: f64 = pow2_f64(-990);

/// Maximum dimension `k` using a fixed stack buffer (`64 * 65 / 2 = 2080` `f64`s) for atomic
/// extreme-scale overflow rollback without heap allocation.
const MAX_STACK_ATOMIC_DIM: usize = 64;
const PACKED_TRI_CAP: usize = MAX_STACK_ATOMIC_DIM * (MAX_STACK_ATOMIC_DIM + 1) / 2;

/// Validate that every upper-triangular entry (`0 <= i <= j < k`) of a `k x k` matrix `a` is
/// finite, returning the maximum absolute upper-triangular magnitude.
///
/// Strict lower entries (`i > j`) are ignored. On error, always reports the canonical earliest
/// column-major linear index `j * k + i`, independent of `a`'s storage strides.
fn validate_upper_and_peak(name: &str, a: MatRef<'_, f64>) -> Result<f64> {
    let k = a.nrows();
    if k == 0 {
        return Ok(0.0);
    }
    k.checked_mul(k).ok_or_else(|| Error::InvalidInput {
        detail: format!("upper-triangular factor dimensions ({k} x {k}) overflow usize"),
    })?;

    let mut peak = 0.0_f64;
    if let Some((data, rs)) = a.try_strided_row_major() {
        let mut clean = true;
        for i in 0..k {
            for &v in &data[i * rs + i..i * rs + k] {
                clean &= v.is_finite();
                let av = v.abs();
                if av > peak {
                    peak = av;
                }
            }
        }
        if clean {
            return Ok(peak);
        }
    } else if let Some((data, cs)) = a.try_strided_col_major() {
        for j in 0..k {
            for (i, &v) in data[j * cs..j * cs + j + 1].iter().enumerate() {
                if !v.is_finite() {
                    return Err(Error::NonFiniteInput {
                        name: name.to_owned(),
                        index: j * k + i,
                    });
                }
                let av = v.abs();
                if av > peak {
                    peak = av;
                }
            }
        }
        return Ok(peak);
    }

    for j in 0..k {
        for i in 0..=j {
            let v = a[(i, j)];
            if !v.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * k + i,
                });
            }
            let av = v.abs();
            if av > peak {
                peak = av;
            }
        }
    }
    Ok(peak)
}

fn zero_strict_lower(mut r: MatMut<'_, f64>) {
    let k = r.nrows();
    if k <= 1 {
        return;
    }
    if r.is_row_major() {
        for i in 1..k {
            if let Some(low) = r.row_slice_mut(i, 0, i) {
                low.fill(0.0);
            } else {
                for j in 0..i {
                    r[(i, j)] = 0.0;
                }
            }
        }
        return;
    }
    if r.is_col_major() {
        for j in 0..(k - 1) {
            if let Some(low) = r.col_slice_mut(j + 1, j, k - 1 - j) {
                low.fill(0.0);
            } else {
                for i in (j + 1)..k {
                    r[(i, j)] = 0.0;
                }
            }
        }
        return;
    }
    for j in 0..(k - 1) {
        for i in (j + 1)..k {
            r[(i, j)] = 0.0;
        }
    }
}

#[inline]
fn rotate_scratch_into_upper_fast(mut r: MatMut<'_, f64>, scratch: &mut [f64], start_col: usize) {
    let k = r.nrows();
    with_fma(
        #[inline(always)]
        || {
            for i in start_col..k {
                let vk = scratch[i];
                if vk == 0.0 {
                    continue;
                }
                if let Some(row_i) = r.row_slice_mut(i, i, k - i) {
                    let (c, s, r_ii) = givens_rotation(row_i[0], vk);
                    row_i[0] = r_ii;
                    for (rij, sj) in row_i[1..].iter_mut().zip(&mut scratch[(i + 1)..k]) {
                        (*rij, *sj) = apply_givens_pair(c, s, *rij, *sj);
                    }
                } else {
                    let (c, s, r_ii) = givens_rotation(r[(i, i)], vk);
                    r[(i, i)] = r_ii;
                    for (offset, sj) in scratch[(i + 1)..k].iter_mut().enumerate() {
                        let j = i + 1 + offset;
                        let rij = r[(i, j)];
                        let (nr, ns) = apply_givens_pair(c, s, rij, *sj);
                        r[(i, j)] = nr;
                        *sj = ns;
                    }
                }
            }
        },
    );
}

#[inline(always)]
fn rotate_upper_row_slice_checked(
    row_i: &mut [f64],
    tail_scratch: &mut [f64],
    vk: f64,
    diag_idx: usize,
) -> Result<()> {
    let (c, s, r_ii) = givens_rotation(row_i[0], vk);
    if !r_ii.is_finite() || !c.is_finite() || !s.is_finite() {
        return Err(Error::NumericalInstability {
            detail: format!(
                "upper-triangular Givens rotation overflowed finite f64 at diagonal {diag_idx}"
            ),
        });
    }
    row_i[0] = r_ii;
    for (rij, sj) in row_i[1..].iter_mut().zip(tail_scratch) {
        let (nr, ns) = apply_givens_pair(c, s, *rij, *sj);
        if !nr.is_finite() || !ns.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "upper-triangular Givens rotation overflowed finite f64 in row {diag_idx}"
                ),
            });
        }
        *rij = nr;
        *sj = ns;
    }
    Ok(())
}

fn rotate_scratch_into_upper_checked(
    mut r: MatMut<'_, f64>,
    scratch: &mut [f64],
    start_col: usize,
) -> Result<()> {
    let k = r.nrows();
    with_fma(
        #[inline(always)]
        || {
            for i in start_col..k {
                let vk = scratch[i];
                if vk == 0.0 {
                    continue;
                }
                if let Some(row_i) = r.row_slice_mut(i, i, k - i) {
                    rotate_upper_row_slice_checked(row_i, &mut scratch[(i + 1)..k], vk, i)?;
                } else {
                    let (c, s, r_ii) = givens_rotation(r[(i, i)], vk);
                    if !r_ii.is_finite() || !c.is_finite() || !s.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "upper-triangular Givens rotation overflowed finite f64 at diagonal {i}"
                            ),
                        });
                    }
                    r[(i, i)] = r_ii;
                    for (offset, sj) in scratch[(i + 1)..k].iter_mut().enumerate() {
                        let j = i + 1 + offset;
                        let rij = r[(i, j)];
                        let (nr, ns) = apply_givens_pair(c, s, rij, *sj);
                        if !nr.is_finite() || !ns.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!(
                                    "upper-triangular Givens rotation overflowed finite f64 in row {i}"
                                ),
                            });
                        }
                        r[(i, j)] = nr;
                        *sj = ns;
                    }
                }
            }
            Ok(())
        },
    )
}

fn pack_upper(src: MatRef<'_, f64>, tri: &mut [f64]) {
    let k = src.nrows();
    let mut offset = 0;
    if let Some((data, rs)) = src.try_strided_row_major() {
        for i in 0..k {
            let len = k - i;
            tri[offset..offset + len].copy_from_slice(&data[i * rs + i..i * rs + k]);
            offset += len;
        }
    } else {
        for i in 0..k {
            for j in i..k {
                tri[offset] = src[(i, j)];
                offset += 1;
            }
        }
    }
}

fn unpack_upper_and_zero_lower(tri: &[f64], mut dst: MatMut<'_, f64>) {
    let k = dst.nrows();
    let mut offset = 0;
    for i in 0..k {
        let len = k - i;
        if let Some(row_i) = dst.row_slice_mut(i, i, len) {
            row_i.copy_from_slice(&tri[offset..offset + len]);
        } else {
            for (d_col, &val) in tri[offset..offset + len].iter().enumerate() {
                dst[(i, i + d_col)] = val;
            }
        }
        offset += len;
    }
    zero_strict_lower(dst);
}

fn rotate_into_packed_upper_checked(
    tri: &mut [f64],
    k: usize,
    scratch: &mut [f64],
    start_col: usize,
) -> Result<()> {
    with_fma(
        #[inline(always)]
        || {
            let mut offset = start_col * k - (start_col * start_col.saturating_sub(1)) / 2;
            for i in start_col..k {
                let len = k - i;
                let row_i = &mut tri[offset..offset + len];
                offset += len;
                let vk = scratch[i];
                if vk == 0.0 {
                    continue;
                }
                rotate_upper_row_slice_checked(row_i, &mut scratch[(i + 1)..k], vk, i)?;
            }
            Ok(())
        },
    )
}

#[inline]
fn copy_src_upper_row(src: MatRef<'_, f64>, r_idx: usize, scratch: &mut [f64]) -> bool {
    let k = src.nrows();
    if let Some((data, rs)) = src.try_strided_row_major() {
        let src_row = &data[r_idx * rs + r_idx..r_idx * rs + k];
        scratch[r_idx..k].copy_from_slice(src_row);
        src_row.iter().any(|&v| v != 0.0)
    } else {
        let mut any_nz = false;
        for (offset, slot) in scratch[r_idx..k].iter_mut().enumerate() {
            let v = src[(r_idx, r_idx + offset)];
            *slot = v;
            any_nz |= v != 0.0;
        }
        any_nz
    }
}

#[cold]
#[inline(never)]
fn update_row_extreme_in_place(
    mut r: MatMut<'_, f64>,
    row: &[f64],
    scratch: &mut [f64],
) -> Result<()> {
    let k = r.nrows();
    if k <= MAX_STACK_ATOMIC_DIM {
        let tri_len = k * (k + 1) / 2;
        let mut tri = [0.0_f64; PACKED_TRI_CAP];
        pack_upper(r.as_ref(), &mut tri[..tri_len]);
        scratch[..k].copy_from_slice(row);
        rotate_into_packed_upper_checked(&mut tri[..tri_len], k, &mut scratch[..k], 0)?;
        unpack_upper_and_zero_lower(&tri[..tri_len], r);
        return Ok(());
    }

    let max_scaled = f64::MAX * INV_OVERFLOW_GUARD;
    let margin = (1.0 - ((k + 4) as f64) * 8.0 * f64::EPSILON).max(0.5);
    let limit_sq = (max_scaled * max_scaled) * margin;
    for (j, &rj) in row.iter().enumerate() {
        let mut sum_sq = (rj * INV_OVERFLOW_GUARD) * (rj * INV_OVERFLOW_GUARD);
        for i in 0..=j {
            let v = r[(i, j)] * INV_OVERFLOW_GUARD;
            sum_sq += v * v;
        }
        if !sum_sq.is_finite() || sum_sq >= limit_sq {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "givens_qr_update_row_in_place column {j} Euclidean norm exceeds safe finite f64 range"
                ),
            });
        }
    }

    scratch[..k].copy_from_slice(row);
    rotate_scratch_into_upper_checked(r.reborrow_mut(), &mut scratch[..k], 0)?;
    zero_strict_lower(r);
    Ok(())
}

#[cold]
#[inline(never)]
fn merge_extreme_in_place(
    mut dst: MatMut<'_, f64>,
    src: MatRef<'_, f64>,
    scratch: &mut [f64],
) -> Result<()> {
    let k = dst.nrows();
    if k <= MAX_STACK_ATOMIC_DIM {
        let tri_len = k * (k + 1) / 2;
        let mut tri = [0.0_f64; PACKED_TRI_CAP];
        pack_upper(dst.as_ref(), &mut tri[..tri_len]);
        for r_idx in 0..k {
            if copy_src_upper_row(src, r_idx, &mut scratch[..k]) {
                rotate_into_packed_upper_checked(&mut tri[..tri_len], k, &mut scratch[..k], r_idx)?;
            }
        }
        unpack_upper_and_zero_lower(&tri[..tri_len], dst);
        return Ok(());
    }

    let max_scaled = f64::MAX * INV_OVERFLOW_GUARD;
    let margin = (1.0 - ((2 * k + 4) as f64) * 8.0 * f64::EPSILON).max(0.5);
    let limit_sq = (max_scaled * max_scaled) * margin;
    for j in 0..k {
        let mut sum_sq = 0.0_f64;
        for i in 0..=j {
            let vd = dst[(i, j)] * INV_OVERFLOW_GUARD;
            let vs = src[(i, j)] * INV_OVERFLOW_GUARD;
            sum_sq += vd * vd + vs * vs;
        }
        if !sum_sq.is_finite() || sum_sq >= limit_sq {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "givens_qr_merge_in_place column {j} Euclidean norm exceeds safe finite f64 range"
                ),
            });
        }
    }

    for r_idx in 0..k {
        if copy_src_upper_row(src, r_idx, &mut scratch[..k]) {
            rotate_scratch_into_upper_checked(dst.reborrow_mut(), &mut scratch[..k], r_idx)?;
        }
    }
    zero_strict_lower(dst);
    Ok(())
}

/// Update a caller-owned $k \times k$ upper-triangular QR factor `r` in place with a new
/// length-$k$ row vector `row` using overflow-safe Givens plane rotations, yielding an updated
/// upper-triangular factor $\tilde{R}$ satisfying $\tilde{R}^\top \tilde{R} = R^\top R + \text{row}^\top \text{row}$.
///
/// Performs strictly `0` heap allocations and never mutates `row`. Entries strictly below the
/// diagonal of `r` (`i > j`) are ignored on input and zeroed on success; on any error, `r` is
/// left completely unmodified.
///
/// Works seamlessly on both row-major (`MatMut::from_row_major_slice_mut`) and column-major
/// (`MatMut::from_col_major_slice_mut` / `Mat`) views with identical FMA evaluation order.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `r` is not square or `row.len() != r.nrows()`,
/// [`Error::InvalidInput`] if `scratch.len() < r.nrows()`, [`Error::NonFiniteInput`] if the
/// upper triangle of `r` or `row` contains `NaN` or `±Inf`, or [`Error::NumericalInstability`]
/// if an intermediate rotation overflows finite `f64`.
pub fn givens_qr_update_row_in_place(
    mut r: MatMut<'_, f64>,
    row: &[f64],
    scratch: &mut [f64],
) -> Result<()> {
    let k = r.nrows();
    if r.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "givens_qr_update_row_in_place square factor r".to_owned(),
            expected: k,
            actual: r.ncols(),
        });
    }
    if row.len() != k {
        return Err(Error::DimensionMismatch {
            context: "givens_qr_update_row_in_place row length".to_owned(),
            expected: k,
            actual: row.len(),
        });
    }
    if scratch.len() < k {
        return Err(Error::InvalidInput {
            detail: format!(
                "givens_qr_update_row_in_place requires scratch.len() >= {k}, got {}",
                scratch.len()
            ),
        });
    }

    let r_peak = validate_upper_and_peak("r", r.as_ref())?;
    validate_finite_slice_named("row", row)?;
    if k == 0 {
        return Ok(());
    }

    let row_peak = row.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    if r_peak.max(row_peak) >= OVERFLOW_GUARD {
        return update_row_extreme_in_place(r, row, scratch);
    }

    scratch[..k].copy_from_slice(row);
    rotate_scratch_into_upper_fast(r.reborrow_mut(), &mut scratch[..k], 0);
    zero_strict_lower(r);
    Ok(())
}

/// Merge an upper-triangular $k \times k$ factor `src` into an upper-triangular $k \times k$
/// factor `dst` in place via band-aware Givens plane rotations ($\approx \frac{2}{3} k^3$ flops),
/// producing $\tilde{R}$ satisfying $\tilde{R}^\top \tilde{R} = R_{\text{dst}}^\top R_{\text{dst}} + R_{\text{src}}^\top R_{\text{src}}$.
///
/// Performs strictly `0` heap allocations, never mutates `src`, ignores strict lower entries
/// (`i > j`) of both `dst` and `src` on input, and zeros the strict lower triangle of `dst` on
/// success. On any error, `dst` is left completely unmodified.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `dst` or `src` is not $k \times k$,
/// [`Error::InvalidInput`] if `scratch.len() < k`, [`Error::NonFiniteInput`] if the upper
/// triangle of `dst` or `src` contains `NaN` or `±Inf`, or [`Error::NumericalInstability`] if
/// an intermediate rotation overflows finite `f64`.
pub fn givens_qr_merge_in_place(
    mut dst: MatMut<'_, f64>,
    src: MatRef<'_, f64>,
    scratch: &mut [f64],
) -> Result<()> {
    let k = dst.nrows();
    if dst.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "givens_qr_merge_in_place square factor dst".to_owned(),
            expected: k,
            actual: dst.ncols(),
        });
    }
    if src.nrows() != k {
        return Err(Error::DimensionMismatch {
            context: "givens_qr_merge_in_place src rows".to_owned(),
            expected: k,
            actual: src.nrows(),
        });
    }
    if src.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "givens_qr_merge_in_place src cols".to_owned(),
            expected: k,
            actual: src.ncols(),
        });
    }
    if scratch.len() < k {
        return Err(Error::InvalidInput {
            detail: format!(
                "givens_qr_merge_in_place requires scratch.len() >= {k}, got {}",
                scratch.len()
            ),
        });
    }

    let dst_peak = validate_upper_and_peak("dst", dst.as_ref())?;
    let src_peak = validate_upper_and_peak("src", src)?;
    if k == 0 {
        return Ok(());
    }

    if dst_peak.max(src_peak) >= OVERFLOW_GUARD {
        return merge_extreme_in_place(dst, src, scratch);
    }

    for r_idx in 0..k {
        if copy_src_upper_row(src, r_idx, &mut scratch[..k]) {
            rotate_scratch_into_upper_fast(dst.reborrow_mut(), &mut scratch[..k], r_idx);
        }
    }
    zero_strict_lower(dst);
    Ok(())
}

/// Scale upper-triangular entries `0..=col` of column `col` in `r` in place by the exact
/// power of two $2^{\text{exp\_delta}}$ with strictly `0` heap allocations.
///
/// Validates finiteness of the upper triangle of `r` and verifies that scaling every entry in
/// `0..=col` neither overflows `f64::MAX` nor loses significand bits in the subnormal or
/// underflow range before mutating `r`, leaving `r` completely unmodified on any error. Entries
/// strictly below the diagonal (`row > col`) and in columns other than `col` are left untouched.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `r` is not square, [`Error::InvalidInput`] if
/// `col >= r.ncols()`, [`Error::NonFiniteInput`] if the upper triangle of `r` contains `NaN` or
/// `±Inf`, or [`Error::NumericalInstability`] if scaling any entry in `0..=col` overflows finite
/// `f64` or discards significand bits in the subnormal/underflow range.
pub fn scale_upper_col_pow2_in_place(
    mut r: MatMut<'_, f64>,
    col: usize,
    exp_delta: i32,
) -> Result<()> {
    let k = r.nrows();
    if r.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "scale_upper_col_pow2_in_place square factor r".to_owned(),
            expected: k,
            actual: r.ncols(),
        });
    }
    if col >= k {
        return Err(Error::InvalidInput {
            detail: format!(
                "scale_upper_col_pow2_in_place col ({col}) out of bounds for {k}x{k} factor"
            ),
        });
    }
    validate_upper_and_peak("r", r.as_ref())?;
    if exp_delta == 0 {
        return Ok(());
    }

    for i in 0..=col {
        let val = r[(i, col)];
        let scaled = scale_by_pow2_exp(val, exp_delta);
        if !scaled.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "scale_upper_col_pow2_in_place overflowed finite f64 at ({i}, {col}) for exp_delta={exp_delta}"
                ),
            });
        }
        let lost_bits = if exp_delta == i32::MIN {
            val != 0.0
        } else {
            scaling_lost_bits(val, scaled, exp_delta)
        };
        if lost_bits {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "scale_upper_col_pow2_in_place lost significand bits at ({i}, {col}) for exp_delta={exp_delta}"
                ),
            });
        }
    }

    if let Some(col_slice) = r.col_slice_mut(0, col, col + 1) {
        for slot in col_slice {
            *slot = scale_by_pow2_exp(*slot, exp_delta);
        }
    } else {
        for i in 0..=col {
            r[(i, col)] = scale_by_pow2_exp(r[(i, col)], exp_delta);
        }
    }
    Ok(())
}

/// Incremental Givens-QR least-squares state maintaining a row-major $(p + 1) \times (p + 1)$
/// upper-triangular augmented factor $R_{\text{aug}} = \begin{pmatrix} R & z \\ 0 & \rho \end{pmatrix}$
/// for stacked observations $[X, y]$.
///
/// Supports:
/// - $O(p^2)$ in-place row updates via [`Self::push_row`] and [`Self::push_weighted_row`] with
///   strictly `0` heap allocations (delegating to [`givens_qr_update_row_in_place`]);
/// - associative, subtraction-free $\approx \frac{2}{3} p^3$ merging of two upper-triangular
///   states via [`Self::merge_in_place`] / [`Self::merge`] (delegating to
///   [`givens_qr_merge_in_place`]);
/// - zero-copy inspection of [`Self::augmented_factor`], [`Self::r_factor`], and
///   [`Self::rhs_projection`];
/// - strictly `0`-allocation triangular back-substitution via [`Self::solve_ls_into`].
#[derive(Debug, Clone)]
pub struct GivensQrState {
    /// Row-major `(p + 1) x (p + 1)` upper-triangular augmented QR factor `[R, z; 0, rho]`.
    r_aug: Vec<f64>,
    /// Reusable length-`2 * (p + 1)` buffer split into `(row_buf, work_buf)` for zero-allocation
    /// delegation to [`givens_qr_update_row_in_place`] and [`givens_qr_merge_in_place`].
    scratch: Vec<f64>,
    /// Number of columns `p` in $R$.
    ncols: usize,
    /// Number of pushed/merged rows.
    n_obs: usize,
}

impl GivensQrState {
    /// Create an empty incremental Givens-QR state for `ncols` design columns ($p \ge 1$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `ncols == 0` or `(ncols + 1)^2` overflows `usize`.
    pub fn new(ncols: usize) -> Result<Self> {
        if ncols == 0 {
            return Err(Error::InvalidInput {
                detail: "GivensQrState::new requires ncols >= 1".to_owned(),
            });
        }
        let d = ncols.checked_add(1).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState ncols ({ncols}) + 1 overflows usize"),
        })?;
        let r_len = d.checked_mul(d).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState augmented dimension ({d} x {d}) overflows usize"),
        })?;
        let scratch_len = d.checked_mul(2).ok_or_else(|| Error::InvalidInput {
            detail: format!("GivensQrState scratch length (2 * {d}) overflows usize"),
        })?;
        Ok(Self {
            r_aug: vec![0.0_f64; r_len],
            scratch: vec![0.0_f64; scratch_len],
            ncols,
            n_obs: 0,
        })
    }

    /// Reset the state to zero observations while retaining allocated buffers (`0` allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.r_aug.fill(0.0);
        self.n_obs = 0;
    }

    /// Number of design columns $p$.
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Total number of observation rows absorbed via pushes and merges.
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Zero-copy row-major view of the full $(p + 1) \times (p + 1)$ upper-triangular augmented
    /// factor $R_{\text{aug}} = \begin{pmatrix} R & z \\ 0 & \rho \end{pmatrix}$.
    #[inline]
    #[must_use]
    pub fn augmented_factor(&self) -> MatRef<'_, f64> {
        let d = self.ncols + 1;
        match MatRef::from_row_major_slice(&self.r_aug, d, d) {
            Ok(v) => v,
            Err(_) => ColRef::from_slice(&[]).as_mat(),
        }
    }

    /// Zero-copy view of the $p \times p$ upper-triangular factor $R$.
    #[inline]
    #[must_use]
    pub fn r_factor(&self) -> MatRef<'_, f64> {
        let p = self.ncols;
        match self.augmented_factor().submatrix(0, 0, p, p) {
            Ok(v) => v,
            Err(_) => ColRef::from_slice(&[]).as_mat(),
        }
    }

    /// Zero-copy $p \times 1$ view of the projected right-hand side $z = Q_1^\top y$ (entries
    /// `0..p` of column `p` in [`Self::augmented_factor`], satisfying $R \hat{\beta} = z$ when
    /// full-rank).
    #[inline]
    #[must_use]
    pub fn rhs_projection(&self) -> MatRef<'_, f64> {
        let p = self.ncols;
        match self.augmented_factor().submatrix(0, p, p, 1) {
            Ok(v) => v,
            Err(_) => ColRef::from_slice(&[]).as_mat(),
        }
    }

    /// Residual Euclidean norm $|\rho| = \|y - X \hat{\beta}\|_2$ when full-rank.
    #[inline]
    #[must_use]
    pub fn residual_norm(&self) -> f64 {
        let p = self.ncols;
        let d = p + 1;
        self.r_aug[p * d + p].abs()
    }

    /// Residual sum of squares $\text{RSS} = \rho^2 = \|y - X \hat{\beta}\|_2^2$.
    #[inline]
    #[must_use]
    pub fn rss(&self) -> f64 {
        let rho = self.residual_norm();
        rho * rho
    }

    /// Push a single unweighted observation row `(x_row, y)` into the upper-triangular factor in
    /// $O(p^2)$ time with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x_row.len() != self.ncols()`,
    /// [`Error::NonFiniteInput`] if `x_row` or `y` contains non-finite values, or
    /// [`Error::NumericalInstability`] if an intermediate rotation overflows `f64::MAX`.
    pub fn push_row(&mut self, x_row: &[f64], y: f64) -> Result<()> {
        let p = self.ncols;
        if x_row.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::push_row x_row length".to_owned(),
                expected: p,
                actual: x_row.len(),
            });
        }
        validate_finite_slice_named("x_row", x_row)?;
        if !y.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        let d = p + 1;
        let (row_buf, work_buf) = self.scratch.split_at_mut(d);
        row_buf[..p].copy_from_slice(x_row);
        row_buf[p] = y;
        let dst = MatMut::from_row_major_slice_mut(&mut self.r_aug, d, d)?;
        givens_qr_update_row_in_place(dst, row_buf, work_buf)?;
        self.n_obs += 1;
        Ok(())
    }

    /// Push a single weighted observation row `(sqrt(w) * x_row, sqrt(w) * y)` with $w \ge 0$ in
    /// $O(p^2)$ time with strictly `0` heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `x_row.len() != self.ncols()`,
    /// [`Error::InvalidInput`] if `weight < 0.0`, [`Error::NonFiniteInput`] if `x_row`, `y`, or
    /// `weight` is non-finite, or [`Error::NumericalInstability`] on scaling/rotation overflow.
    pub fn push_weighted_row(&mut self, x_row: &[f64], y: f64, weight: f64) -> Result<()> {
        let p = self.ncols;
        if x_row.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::push_weighted_row x_row length".to_owned(),
                expected: p,
                actual: x_row.len(),
            });
        }
        validate_finite_slice_named("x_row", x_row)?;
        if !y.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "y".to_owned(),
                index: 0,
            });
        }
        if !weight.is_finite() {
            return Err(Error::NonFiniteInput {
                name: "weight".to_owned(),
                index: 0,
            });
        }
        if weight < 0.0 {
            return Err(Error::InvalidInput {
                detail: format!(
                    "GivensQrState::push_weighted_row weight must be >= 0, got {weight}"
                ),
            });
        }
        if weight == 0.0 {
            return Ok(());
        }
        let d = p + 1;
        let (row_buf, work_buf) = self.scratch.split_at_mut(d);
        let sw = weight.sqrt();
        for (dst_slot, &xi) in row_buf[..p].iter_mut().zip(x_row.iter()) {
            let scaled = sw * xi;
            if !scaled.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "GivensQrState::push_weighted_row scaled x_row overflowed f64"
                        .to_owned(),
                });
            }
            *dst_slot = scaled;
        }
        let sy = sw * y;
        if !sy.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::push_weighted_row scaled y overflowed f64".to_owned(),
            });
        }
        row_buf[p] = sy;
        let dst = MatMut::from_row_major_slice_mut(&mut self.r_aug, d, d)?;
        givens_qr_update_row_in_place(dst, row_buf, work_buf)?;
        self.n_obs += 1;
        Ok(())
    }

    /// Associatively merge `other`'s upper-triangular augmented factor into `self` in place via
    /// band-aware Givens rotations ($\approx \frac{2}{3} p^3$ flops, strictly `0` heap
    /// allocations).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `self.ncols() != other.ncols()`, or
    /// [`Error::NumericalInstability`] if an intermediate rotation overflows `f64::MAX`.
    pub fn merge_in_place(&mut self, other: &Self) -> Result<()> {
        if self.ncols != other.ncols {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::merge_in_place ncols".to_owned(),
                expected: self.ncols,
                actual: other.ncols,
            });
        }
        if other.n_obs == 0 {
            return Ok(());
        }
        let d = self.ncols + 1;
        let dst = MatMut::from_row_major_slice_mut(&mut self.r_aug, d, d)?;
        let src = other.augmented_factor();
        givens_qr_merge_in_place(dst, src, &mut self.scratch[..d])?;
        self.n_obs = self.n_obs.saturating_add(other.n_obs);
        Ok(())
    }

    /// Return a new [`GivensQrState`] equal to the associative merge of `self` and `other`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `self.ncols() != other.ncols()`, or
    /// [`Error::NumericalInstability`] if an intermediate rotation overflows `f64::MAX`.
    pub fn merge(&self, other: &Self) -> Result<Self> {
        let mut merged = self.clone();
        merged.merge_in_place(other)?;
        Ok(merged)
    }

    /// Solve $R \beta = z$ into `out` with strictly `0` heap allocations.
    ///
    /// Fails closed with [`Error::SingularMatrix`] if fewer than `p` observations have been
    /// absorbed or if any diagonal entry satisfies $|R_{jj}| \le \text{tol} \cdot \max_k |R_{kk}|$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `tol < 0.0`, [`Error::NonFiniteInput`] if `tol` is
    /// non-finite, [`Error::DimensionMismatch`] if `out.len() != self.ncols()`,
    /// [`Error::SingularMatrix`] if rank-deficient, or [`Error::NumericalInstability`] on
    /// overflow or unrepresentable underflow.
    pub fn solve_ls_into(&self, tol: f64, mut out: ColMut<'_, f64>) -> Result<()> {
        validate_tolerance("tol", tol)?;
        let p = self.ncols;
        let d = p + 1;
        if out.len() != p {
            return Err(Error::DimensionMismatch {
                context: "GivensQrState::solve_ls_into out length".to_owned(),
                expected: p,
                actual: out.len(),
            });
        }
        if self.n_obs < p {
            return Err(Error::SingularMatrix {
                detail: format!(
                    "GivensQrState has only {} observation(s), fewer than ncols={p}",
                    self.n_obs
                ),
            });
        }

        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let diag = self.r_aug[j * d + j].abs();
            if !diag.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("GivensQrState diagonal R[{j},{j}] is non-finite"),
                });
            }
            if diag > max_diag {
                max_diag = diag;
            }
        }
        if max_diag <= 0.0 {
            return Err(Error::SingularMatrix {
                detail: "GivensQrState R diagonal is identically zero".to_owned(),
            });
        }
        let thresh = tol * max_diag;
        for j in 0..p {
            let diag = self.r_aug[j * d + j].abs();
            if diag <= thresh {
                return Err(Error::SingularMatrix {
                    detail: format!(
                        "GivensQrState rank-deficient at column {j}: |R[{j},{j}]| = {diag:.3e} <= {thresh:.3e}"
                    ),
                });
            }
        }

        let out_slice = out.as_mut_slice();
        for (i, slot) in out_slice.iter_mut().enumerate() {
            *slot = self.r_aug[i * d + p];
        }
        let had_nonzero_z = out_slice.iter().any(|&v| v != 0.0);
        trsv_upper_in_place(self.r_factor(), out_slice)?;
        if out_slice.iter().any(|v| !v.is_finite()) {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::solve_ls_into produced non-finite solution".to_owned(),
            });
        }
        if had_nonzero_z && !out_slice.iter().any(|&v| v != 0.0) {
            return Err(Error::NumericalInstability {
                detail: "GivensQrState::solve_ls_into underflowed to zero".to_owned(),
            });
        }
        Ok(())
    }

    /// Solve $R \beta = z$ and return a newly allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::solve_ls_into`] or [`Error::AllocationFailed`].
    pub fn solve_ls(&self, tol: f64) -> Result<Col<f64>> {
        let mut out = Col::<f64>::try_zeros(self.ncols)?;
        self.solve_ls_into(tol, out.as_mut())?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use linearspan_blas::{gemm, gemv};
    use linearspan_core::{
        Col, Error, Mat, MatMut, MatRef, Par, Workspace, frobenius_norm, l2_norm,
    };

    use super::{
        GivensQrState, givens_qr_merge_in_place, givens_qr_update_row_in_place,
        scale_upper_col_pow2_in_place,
    };
    use crate::qr_small::SmallQr;

    fn bits_vec(xs: &[f64]) -> Vec<u64> {
        xs.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn issue_9_centered_column_axpy_and_merge_regression_preserves_sources() {
        // Two 1-column + 1-RHS blocks:
        // Left block raw values [10, 12] centered at 10 -> rows [1, 0], [1, 2].
        // Right block raw values [20, 22] centered at 20 -> rows [1, 0], [1, 2].
        let mut left_buf = [0.0_f64; 4];
        let mut right_buf = [0.0_f64; 4];
        let mut scratch = [0.0_f64; 2];

        for row in [[1.0, 0.0], [1.0, 2.0]] {
            let left_mut = MatMut::from_row_major_slice_mut(&mut left_buf, 2, 2).unwrap();
            givens_qr_update_row_in_place(left_mut, &row, &mut scratch).unwrap();
            let right_mut = MatMut::from_row_major_slice_mut(&mut right_buf, 2, 2).unwrap();
            givens_qr_update_row_in_place(right_mut, &row, &mut scratch).unwrap();
        }

        let left_bits_before = bits_vec(&left_buf);
        let right_bits_before = bits_vec(&right_buf);

        // Copy right factor into caller-owned `dst`, shift last column by `+10.0 * col(0)`
        // over `0..=0`, and merge `left` into `dst`.
        let mut dst_buf = right_buf;
        {
            let mut dst = MatMut::from_row_major_slice_mut(&mut dst_buf, 2, 2).unwrap();
            let a = 0_usize;
            let last = 1_usize;
            let delta = 10.0_f64;
            for i in 0..=a {
                dst[(i, last)] += delta * dst[(i, a)];
            }
            let left_ref = MatRef::from_row_major_slice(&left_buf, 2, 2).unwrap();
            givens_qr_merge_in_place(dst, left_ref, &mut scratch).unwrap();
        }

        // Neither source factor was mutated.
        assert_eq!(bits_vec(&left_buf), left_bits_before);
        assert_eq!(bits_vec(&right_buf), right_bits_before);

        // Strict lower triangle is zero; solve R[0,0] * coef = R[0,1] -> 6.0 and rho^2 -> 104.0.
        let dst_view = MatRef::from_row_major_slice(&dst_buf, 2, 2).unwrap();
        assert_eq!(dst_view[(1, 0)], 0.0);
        let coef = dst_view[(0, 1)] / dst_view[(0, 0)];
        let rho_sq = dst_view[(1, 1)] * dst_view[(1, 1)];
        assert!((coef - 6.0).abs() <= 1e-14, "coef={coef}");
        assert!((rho_sq - 104.0).abs() <= 1e-13, "rho_sq={rho_sq}");

        // Direct unsplit QR fit in the first block's coordinate system: rows [1,0], [1,2], [1,10], [1,12].
        let mut direct_buf = [0.0_f64; 4];
        for row in [[1.0, 0.0], [1.0, 2.0], [1.0, 10.0], [1.0, 12.0]] {
            let direct_mut = MatMut::from_row_major_slice_mut(&mut direct_buf, 2, 2).unwrap();
            givens_qr_update_row_in_place(direct_mut, &row, &mut scratch).unwrap();
        }
        let direct = MatRef::from_row_major_slice(&direct_buf, 2, 2).unwrap();
        let direct_coef = direct[(0, 1)] / direct[(0, 0)];
        let direct_rho_sq = direct[(1, 1)] * direct[(1, 1)];
        assert!((coef - direct_coef).abs() <= 1e-14);
        assert!((rho_sq - direct_rho_sq).abs() <= 1e-13);

        // Same workflow directly from `GivensQrState::augmented_factor()`.
        let mut st_left = GivensQrState::new(1).unwrap();
        let mut st_right = GivensQrState::new(1).unwrap();
        for &y in &[0.0, 2.0] {
            st_left.push_row(&[1.0], y).unwrap();
            st_right.push_row(&[1.0], y).unwrap();
        }
        let mut dst_mat = Mat::<f64>::zeros_row_major(2, 2);
        dst_mat
            .as_mut()
            .copy_from(st_right.augmented_factor())
            .unwrap();
        dst_mat[(0, 1)] += 10.0 * dst_mat[(0, 0)];
        givens_qr_merge_in_place(dst_mat.as_mut(), st_left.augmented_factor(), &mut scratch)
            .unwrap();
        assert!((dst_mat[(0, 1)] / dst_mat[(0, 0)] - 6.0).abs() <= 1e-14);
        assert!((dst_mat[(1, 1)] * dst_mat[(1, 1)] - 104.0).abs() <= 1e-13);
    }

    #[test]
    fn multi_column_weighted_merge_matches_direct_gram_and_is_associative() {
        let m = 72;
        let k = 8;
        let x_w = Mat::from_fn(m, k, |i, j| {
            let w = (0.35 + ((i * 7 + 3) % 11) as f64 * 0.25).sqrt();
            let raw = if j == 0 {
                1.0
            } else {
                let t = (i as f64 - 36.0) / 36.0;
                t.powi((j % 5) as i32) + 0.3 * (((i + 1) * (j + 2)) as f64 * 0.41).sin()
            };
            w * raw
        });

        let mut c1 = Mat::<f64>::zeros_row_major(k, k);
        let mut c2 = Mat::<f64>::zeros_row_major(k, k);
        let mut c3 = Mat::<f64>::zeros_row_major(k, k);
        let mut row = vec![0.0_f64; k];
        let mut scratch = vec![0.0_f64; k];
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = x_w[(i, j)];
            }
            let target = if i < 19 {
                c1.as_mut()
            } else if i < 47 {
                c2.as_mut()
            } else {
                c3.as_mut()
            };
            givens_qr_update_row_in_place(target, &row, &mut scratch).unwrap();
        }

        // Left-associated `(c1 merge c2) merge c3` vs right-associated `c1 merge (c2 merge c3)`.
        let mut left_assoc = c1.clone();
        givens_qr_merge_in_place(left_assoc.as_mut(), c2.as_ref(), &mut scratch).unwrap();
        givens_qr_merge_in_place(left_assoc.as_mut(), c3.as_ref(), &mut scratch).unwrap();

        let mut c23 = c2.clone();
        givens_qr_merge_in_place(c23.as_mut(), c3.as_ref(), &mut scratch).unwrap();
        let mut right_assoc = c1.clone();
        givens_qr_merge_in_place(right_assoc.as_mut(), c23.as_ref(), &mut scratch).unwrap();

        let xtx = gemm(x_w.as_ref().transpose(), x_w.as_ref(), Par::Seq).unwrap();
        let x_norm_sq = frobenius_norm(x_w.as_ref()).unwrap().powi(2);

        for merged in [&left_assoc, &right_assoc] {
            for i in 1..k {
                for j in 0..i {
                    assert_eq!(merged[(i, j)], 0.0);
                }
            }
            let rtr = gemm(merged.as_ref().transpose(), merged.as_ref(), Par::Seq).unwrap();
            let diff = Mat::from_fn(k, k, |i, j| rtr[(i, j)] - xtx[(i, j)]);
            let err = frobenius_norm(diff.as_ref()).unwrap();
            assert!(
                err <= 1e-12 * x_norm_sq,
                "Gram parity failed: err={err:.3e}, bound={:.3e}",
                1e-12 * x_norm_sq
            );
        }
    }

    #[test]
    fn row_major_and_col_major_buffers_match_bitwise_for_k_0_1_16() {
        for k in [0_usize, 1, 16] {
            let mut rm_a = vec![0.0_f64; k * k];
            let mut cm_a = Mat::<f64>::zeros(k, k);
            let mut rm_b = vec![0.0_f64; k * k];
            let mut cm_b = Mat::<f64>::zeros(k, k);
            // Oversized scratch works cleanly alongside exact-length scratch.
            let mut scratch_rm = vec![-99.0_f64; k];
            let mut scratch_cm = vec![42.0_f64; k + 5];

            let n_rows = (2 * k).max(4);
            for r_idx in 0..n_rows {
                let row: Vec<f64> = (0..k)
                    .map(|j| (((r_idx + 1) * (j + 3)) as f64 * 0.63).cos() - 0.2 * (j as f64))
                    .collect();
                let row_snapshot = bits_vec(&row);
                if r_idx % 2 == 0 {
                    let v_rm = MatMut::from_row_major_slice_mut(&mut rm_a, k, k).unwrap();
                    givens_qr_update_row_in_place(v_rm, &row, &mut scratch_rm).unwrap();
                    givens_qr_update_row_in_place(cm_a.as_mut(), &row, &mut scratch_cm).unwrap();
                } else {
                    let v_rm = MatMut::from_row_major_slice_mut(&mut rm_b, k, k).unwrap();
                    givens_qr_update_row_in_place(v_rm, &row, &mut scratch_rm).unwrap();
                    givens_qr_update_row_in_place(cm_b.as_mut(), &row, &mut scratch_cm).unwrap();
                }
                // Input `row` slice is never mutated.
                assert_eq!(bits_vec(&row), row_snapshot);
            }

            {
                let dst_rm = MatMut::from_row_major_slice_mut(&mut rm_a, k, k).unwrap();
                let src_rm = MatRef::from_row_major_slice(&rm_b, k, k).unwrap();
                givens_qr_merge_in_place(dst_rm, src_rm, &mut scratch_rm).unwrap();
            }
            givens_qr_merge_in_place(cm_a.as_mut(), cm_b.as_ref(), &mut scratch_cm).unwrap();

            let final_rm = MatRef::from_row_major_slice(&rm_a, k, k).unwrap();
            for i in 0..k {
                for j in 0..k {
                    assert_eq!(
                        final_rm[(i, j)].to_bits(),
                        cm_a[(i, j)].to_bits(),
                        "k={k} layout mismatch at ({i}, {j})"
                    );
                    if i > j {
                        assert_eq!(cm_a[(i, j)], 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn scale_upper_col_pow2_exact_overflow_subnormal_and_bounds() {
        // 1. Exact bit-preserving scaling on both row-major and col-major views, preserving
        // strict lower entries and all other columns.
        let init_rm = [
            1.5, -3.25, 0.75, //
            99.0, 2.5, -0.0, //
            -77.0, 88.0, 4.125,
        ];
        let mut buf_rm = init_rm;
        let mut mat_cm = Mat::from_fn(3, 3, |i, j| init_rm[i * 3 + j]);

        scale_upper_col_pow2_in_place(
            MatMut::from_row_major_slice_mut(&mut buf_rm, 3, 3).unwrap(),
            2,
            3,
        )
        .unwrap();
        scale_upper_col_pow2_in_place(mat_cm.as_mut(), 2, 3).unwrap();

        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(buf_rm[i * 3 + j].to_bits(), mat_cm[(i, j)].to_bits());
            }
        }
        assert_eq!(mat_cm[(0, 2)], 6.0);
        assert_eq!(mat_cm[(1, 2)].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(mat_cm[(2, 2)], 33.0);
        // Untouched strict lower entries and other columns.
        assert_eq!(mat_cm[(1, 0)], 99.0);
        assert_eq!(mat_cm[(2, 1)], 88.0);
        assert_eq!(mat_cm[(0, 1)], -3.25);

        // `exp_delta = 0` is a bitwise no-op (preserving `-0.0`).
        let before_zero = bits_vec(&buf_rm);
        scale_upper_col_pow2_in_place(
            MatMut::from_row_major_slice_mut(&mut buf_rm, 3, 3).unwrap(),
            2,
            0,
        )
        .unwrap();
        assert_eq!(bits_vec(&buf_rm), before_zero);

        // Exact subnormal power-of-two scaling (zero bits lost) succeeds and roundtrips bit-exactly.
        let mut exact_sub = [1.5, 0.5, 0.0, 2.0];
        scale_upper_col_pow2_in_place(
            MatMut::from_row_major_slice_mut(&mut exact_sub, 2, 2).unwrap(),
            1,
            -1025,
        )
        .unwrap();
        assert!(exact_sub[1].abs() < f64::MIN_POSITIVE);
        scale_upper_col_pow2_in_place(
            MatMut::from_row_major_slice_mut(&mut exact_sub, 2, 2).unwrap(),
            1,
            1025,
        )
        .unwrap();
        assert_eq!(exact_sub, [1.5, 0.5, 0.0, 2.0]);

        // 2. Overflow fails closed with `NumericalInstability` without partially mutating `r`
        // (entry `(0, 1) = 1.0` would fit, `(1, 1) = 1e308` overflows -> `(0, 1)` MUST stay `1.0`).
        let mut ovf_buf = [2.0, 1.0, 0.0, 1e308];
        let ovf_before = bits_vec(&ovf_buf);
        for exp in [10, i32::MAX] {
            let err = scale_upper_col_pow2_in_place(
                MatMut::from_row_major_slice_mut(&mut ovf_buf, 2, 2).unwrap(),
                1,
                exp,
            )
            .unwrap_err();
            assert!(matches!(err, Error::NumericalInstability { .. }));
            assert_eq!(bits_vec(&ovf_buf), ovf_before);
        }

        // 3. Subnormal precision loss (including carry into `MIN_POSITIVE`, LSB rounding,
        // underflow to zero, and `i32::MIN`) fails closed without partially mutating `r`.
        let carry_to_min_norm = (2.0 * f64::MIN_POSITIVE).next_down();
        for (bad_val, exp) in [
            (1.0 + f64::EPSILON, -1023),
            (carry_to_min_norm, -1),
            (1.0, -1075),
            (1.0, i32::MIN),
        ] {
            let mut sub_buf = [2.0, 4.0, 0.0, bad_val];
            let sub_before = bits_vec(&sub_buf);
            let err = scale_upper_col_pow2_in_place(
                MatMut::from_row_major_slice_mut(&mut sub_buf, 2, 2).unwrap(),
                1,
                exp,
            )
            .unwrap_err();
            assert!(
                matches!(err, Error::NumericalInstability { .. }),
                "expected NumericalInstability for val={bad_val:e}, exp={exp}"
            );
            assert_eq!(bits_vec(&sub_buf), sub_before);
        }

        // 4. Out-of-bounds `col >= k` (including `0x0`) returns `InvalidInput` preserving `r`.
        let err_oob = scale_upper_col_pow2_in_place(
            MatMut::from_row_major_slice_mut(&mut buf_rm, 3, 3).unwrap(),
            3,
            1,
        )
        .unwrap_err();
        assert!(matches!(err_oob, Error::InvalidInput { .. }));
        assert_eq!(bits_vec(&buf_rm), before_zero);

        let mut empty = [];
        let err_empty = scale_upper_col_pow2_in_place(
            MatMut::from_row_major_slice_mut(&mut empty, 0, 0).unwrap(),
            0,
            1,
        )
        .unwrap_err();
        assert!(matches!(err_empty, Error::InvalidInput { .. }));
    }

    #[test]
    fn fail_closed_validation_poisoned_lower_triangle_and_atomic_overflow() {
        let mut rect = [0.0_f64; 6];
        let mut scratch = [0.0_f64; 4];

        // Non-square factors -> DimensionMismatch.
        assert!(matches!(
            givens_qr_update_row_in_place(
                MatMut::from_row_major_slice_mut(&mut rect, 2, 3).unwrap(),
                &[1.0, 2.0],
                &mut scratch,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            givens_qr_merge_in_place(
                MatMut::from_row_major_slice_mut(&mut rect, 2, 3).unwrap(),
                MatRef::from_row_major_slice(&[0.0; 4], 2, 2).unwrap(),
                &mut scratch,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            scale_upper_col_pow2_in_place(
                MatMut::from_row_major_slice_mut(&mut rect, 3, 2).unwrap(),
                0,
                1,
            ),
            Err(Error::DimensionMismatch { .. })
        ));

        // Mismatched row length or `src` dimensions -> DimensionMismatch.
        let mut sq = [1.0, 2.0, 0.0, 3.0];
        let sq_before = bits_vec(&sq);
        assert!(matches!(
            givens_qr_update_row_in_place(
                MatMut::from_row_major_slice_mut(&mut sq, 2, 2).unwrap(),
                &[1.0, 2.0, 3.0],
                &mut scratch,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            givens_qr_merge_in_place(
                MatMut::from_row_major_slice_mut(&mut sq, 2, 2).unwrap(),
                MatRef::from_row_major_slice(&[0.0; 9], 3, 3).unwrap(),
                &mut scratch,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert_eq!(bits_vec(&sq), sq_before);

        // Undersized scratch -> InvalidInput without mutating target.
        let mut short_scratch = [0.0_f64; 1];
        assert!(matches!(
            givens_qr_update_row_in_place(
                MatMut::from_row_major_slice_mut(&mut sq, 2, 2).unwrap(),
                &[1.0, 2.0],
                &mut short_scratch,
            ),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            givens_qr_merge_in_place(
                MatMut::from_row_major_slice_mut(&mut sq, 2, 2).unwrap(),
                MatRef::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap(),
                &mut short_scratch,
            ),
            Err(Error::InvalidInput { .. })
        ));
        assert_eq!(bits_vec(&sq), sq_before);

        // Non-finite upper-triangular entries or row entries -> NonFiniteInput with canonical
        // column-major index, preserving destination bitwise.
        assert_eq!(
            givens_qr_update_row_in_place(
                MatMut::from_row_major_slice_mut(&mut sq, 2, 2).unwrap(),
                &[1.0, f64::NAN],
                &mut scratch,
            ),
            Err(Error::NonFiniteInput {
                name: "row".to_owned(),
                index: 1,
            })
        );
        assert_eq!(bits_vec(&sq), sq_before);

        let bad_src = [1.0, f64::NEG_INFINITY, 0.0, 2.0];
        // Entry (0, 1) has canonical column-major offset `1 * 2 + 0 = 2`.
        assert_eq!(
            givens_qr_merge_in_place(
                MatMut::from_row_major_slice_mut(&mut sq, 2, 2).unwrap(),
                MatRef::from_row_major_slice(&bad_src, 2, 2).unwrap(),
                &mut scratch,
            ),
            Err(Error::NonFiniteInput {
                name: "src".to_owned(),
                index: 2,
            })
        );
        assert_eq!(bits_vec(&sq), sq_before);

        let mut bad_r = [1.0, f64::NAN, 0.0, 2.0];
        assert_eq!(
            scale_upper_col_pow2_in_place(
                MatMut::from_row_major_slice_mut(&mut bad_r, 2, 2).unwrap(),
                0,
                0,
            ),
            Err(Error::NonFiniteInput {
                name: "r".to_owned(),
                index: 2,
            })
        );

        // Poisoned strict lower triangle (`NaN` / `Inf`) in `src` and `dst`:
        // ignored in `src` (and preserved in `src`), zeroed in `dst` on success!
        let poisoned_src = [
            3.0,
            1.0,
            2.0, //
            f64::NAN,
            4.0,
            -1.0, //
            f64::INFINITY,
            f64::NEG_INFINITY,
            5.0,
        ];
        let src_bits = bits_vec(&poisoned_src);
        let mut poisoned_dst = [
            4.0,
            0.0,
            0.0, //
            f64::NAN,
            3.0,
            0.0, //
            f64::NAN,
            f64::INFINITY,
            12.0,
        ];
        givens_qr_merge_in_place(
            MatMut::from_row_major_slice_mut(&mut poisoned_dst, 3, 3).unwrap(),
            MatRef::from_row_major_slice(&poisoned_src, 3, 3).unwrap(),
            &mut scratch,
        )
        .unwrap();
        assert_eq!(bits_vec(&poisoned_src), src_bits);
        assert_eq!(poisoned_dst[3], 0.0);
        assert_eq!(poisoned_dst[6], 0.0);
        assert_eq!(poisoned_dst[7], 0.0);
        assert!((poisoned_dst[0] - 5.0).abs() <= 1e-14);

        // Near-MAX representable case: row 0 (`c = 0.6, s = 0.8`) shrinks `1.5e308` to `0.9e308`,
        // so `hypot(1.5e308, 0.9e308) = sqrt(3.06) * 1e308 < f64::MAX` succeeds without spurious overflow.
        let mut fit_dst = [3.0, 1.0, 0.0, 1.5e308];
        givens_qr_update_row_in_place(
            MatMut::from_row_major_slice_mut(&mut fit_dst, 2, 2).unwrap(),
            &[4.0, 1.5e308],
            &mut scratch,
        )
        .unwrap();
        assert!((fit_dst[3] / 1e308 - 3.06_f64.sqrt()).abs() <= 1e-12);

        // Atomic overflow rollback: row 0 (`c = 0.6, s = 0.8`) rotates cleanly (`1.28e308`,
        // `0.96e308`), then row 1 overflows `hypot(1.6e308, 0.96e308) > f64::MAX` -> destination
        // MUST remain bitwise untouched!
        let mut extreme_dst = [3.0, 1.0, 0.0, 1.6e308];
        let extreme_before = bits_vec(&extreme_dst);
        let err_upd = givens_qr_update_row_in_place(
            MatMut::from_row_major_slice_mut(&mut extreme_dst, 2, 2).unwrap(),
            &[4.0, 1.6e308],
            &mut scratch,
        )
        .unwrap_err();
        assert!(matches!(err_upd, Error::NumericalInstability { .. }));
        assert_eq!(bits_vec(&extreme_dst), extreme_before);

        let extreme_src = [4.0, 0.0, 0.0, 1.6e308];
        let err_mrg = givens_qr_merge_in_place(
            MatMut::from_row_major_slice_mut(&mut extreme_dst, 2, 2).unwrap(),
            MatRef::from_row_major_slice(&extreme_src, 2, 2).unwrap(),
            &mut scratch,
        )
        .unwrap_err();
        assert!(matches!(err_mrg, Error::NumericalInstability { .. }));
        assert_eq!(bits_vec(&extreme_dst), extreme_before);
    }

    #[test]
    fn givens_qr_state_push_merge_accessors_and_fail_closed_extremes() {
        let m = 80;
        let p = 6;
        let a = Mat::from_fn(m, p, |i, j| {
            if j == 0 {
                1.0
            } else {
                let t = ((i as f64) - 40.0) / 40.0;
                t.powi(j as i32) + 0.15 * ((i * (j + 1)) as f64).sin()
            }
        });
        let beta_true = Col::from_slice(&[1.2, -0.8, 0.45, -0.3, 0.2, 0.1]);
        let noise: Vec<f64> = (0..m).map(|i| 0.05 * ((i * 11 + 3) as f64).cos()).collect();
        let y_clean = gemv(a.as_ref(), beta_true.as_slice()).unwrap();
        let y = Col::from_fn(m, |i| y_clean[i] + noise[i]);

        // Batch reference via SmallQr.
        let mut ws = Workspace::new();
        let mut beta_batch = Col::<f64>::zeros(p);
        SmallQr::solve_ls_into(
            a.as_ref(),
            y.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            beta_batch.as_mut(),
            &mut ws,
        )
        .unwrap();
        let fitted = gemv(a.as_ref(), beta_batch.as_slice()).unwrap();
        let true_resid: Vec<f64> = (0..m).map(|i| y[i] - fitted[i]).collect();
        let batch_rss = l2_norm(&true_resid).powi(2);

        // 1. Sequential push_row over all m rows + factor accessors verification.
        let mut seq_state = GivensQrState::new(p).unwrap();
        let mut row = vec![0.0_f64; p];
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = a[(i, j)];
            }
            seq_state.push_row(&row, y[i]).unwrap();
        }
        assert_eq!(seq_state.n_obs(), m);

        let aug = seq_state.augmented_factor();
        let r_fac = seq_state.r_factor();
        let z_proj = seq_state.rhs_projection();
        assert_eq!(aug.shape(), (p + 1, p + 1));
        assert!(aug.is_row_major());
        assert_eq!(r_fac.shape(), (p, p));
        assert_eq!(z_proj.shape(), (p, 1));
        for i in 0..p {
            assert_eq!(z_proj[(i, 0)].to_bits(), aug[(i, p)].to_bits());
            for j in 0..p {
                assert_eq!(r_fac[(i, j)].to_bits(), aug[(i, j)].to_bits());
            }
        }
        assert_eq!(
            aug[(p, p)].abs().to_bits(),
            seq_state.residual_norm().to_bits()
        );

        let beta_seq = seq_state.solve_ls(1e-12).unwrap();
        let r_beta = gemv(r_fac, beta_seq.as_slice()).unwrap();
        for j in 0..p {
            assert!((beta_seq[j] - beta_batch[j]).abs() <= 1e-12);
            assert!((r_beta[j] - z_proj[(j, 0)]).abs() <= 1e-12);
        }
        assert!((seq_state.rss() - batch_rss).abs() <= 1e-12);

        // 2. Two-stack split & associative merge across 3 disjoint chunks.
        let mut s1 = GivensQrState::new(p).unwrap();
        let mut s2 = GivensQrState::new(p).unwrap();
        let mut s3 = GivensQrState::new(p).unwrap();
        for i in 0..m {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = a[(i, j)];
            }
            if i < 23 {
                s1.push_row(&row, y[i]).unwrap();
            } else if i < 57 {
                s2.push_row(&row, y[i]).unwrap();
            } else {
                s3.push_row(&row, y[i]).unwrap();
            }
        }
        let mut merged = s1.merge(&s2).unwrap();
        merged.merge_in_place(&s3).unwrap();
        assert_eq!(merged.n_obs(), m);
        let beta_merged = merged.solve_ls(1e-12).unwrap();
        for j in 0..p {
            assert!((beta_merged[j] - beta_batch[j]).abs() <= 1e-12);
        }
        assert!((merged.rss() - batch_rss).abs() <= 1e-12);

        // 3. Weighted overflow and unrepresentable solve underflow fail closed.
        let mut g_ovf = GivensQrState::new(2).unwrap();
        assert!(matches!(
            g_ovf.push_weighted_row(&[1e200, 1.0], 1.0, 1e300),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(g_ovf.n_obs(), 0);

        let mut g_udf = GivensQrState::new(2).unwrap();
        g_udf.push_row(&[1e300, 0.0], 1e-300).unwrap();
        g_udf.push_row(&[0.0, 1e300], -1e-300).unwrap();
        assert!(matches!(
            g_udf.solve_ls(1e-12),
            Err(Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn column_pow2_scaling_commutes_with_qr_and_strided_subviews_ignore_padding() {
        let m = 24;
        let k = 5;
        let shifts = [4_i32, -3, 0, 7, -5];
        let x = Mat::from_fn(m, k, |i, j| {
            ((i + 1) as f64 * 0.25).powi((j % 4) as i32)
                + 0.4 * (((i + 2) * (j + 1)) as f64 * 0.53).sin()
        });
        let x_scaled = Mat::from_fn(m, k, |i, j| crate::scale_by_pow2_exp(x[(i, j)], shifts[j]));

        // Padded parent buffer with NaN sentinels outside the interior `k x k` subview.
        let mut padded = Mat::from_fn_row_major(k + 2, k + 2, |_, _| f64::NAN);
        {
            let mut sub = padded.as_mut().submatrix_mut(1, 1, k, k).unwrap();
            sub.fill(0.0);
            let mut row = vec![0.0_f64; k];
            let mut scratch = vec![0.0_f64; k];
            for i in 0..m {
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
                givens_qr_update_row_in_place(sub.reborrow_mut(), &row, &mut scratch).unwrap();
            }
            for (col, &e) in shifts.iter().enumerate() {
                scale_upper_col_pow2_in_place(sub.reborrow_mut(), col, e).unwrap();
            }
        }

        // Exterior padding remains NaN; interior `(R D)^T (R D)` matches `(X D)^T (X D)`.
        assert!(padded[(0, 0)].is_nan());
        assert!(padded[(k + 1, k + 1)].is_nan());
        let r_sub = padded.as_ref().submatrix(1, 1, k, k).unwrap();
        let rtr = gemm(r_sub.transpose(), r_sub, Par::Seq).unwrap();
        let xtx = gemm(x_scaled.as_ref().transpose(), x_scaled.as_ref(), Par::Seq).unwrap();
        let scale_sq = frobenius_norm(x_scaled.as_ref()).unwrap().powi(2);
        let diff = Mat::from_fn(k, k, |i, j| rtr[(i, j)] - xtx[(i, j)]);
        assert!(frobenius_norm(diff.as_ref()).unwrap() <= 1e-12 * scale_sq);
    }
}
