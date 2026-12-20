//! Matrix-free symmetric low-rank-plus-diagonal linear operator (`alpha * B^T * B + diag(d)`).
//!
//! Evaluates matrix-vector products `y = (alpha * B^T * B + diag(d)) * v` and quadratic forms
//! `v^T * (alpha * B^T * B + diag(d)) * v = alpha * ||B * v||_2^2 + sum_i d_i * v_i^2` in
//! `O(T * N)` time and `O(T)` scratch space without materializing the dense `N × N` matrix.

use core::cmp::Ordering;

use linearspan_core::{
    Col, Error, MatRef, Result, Workspace,
    exact::{scaled_triple_sum, sum_scaled_triple_products},
    norm::scale_by_pow2_exp,
    validate_finite_mat_named, validate_finite_slice_named,
};

use crate::blas1::with_fma;
use crate::blas2::gemv_panel_into;
use crate::blas3::check_factor_size;

// Nonzero magnitudes in [2^-150, 2^150) keep every intermediate product in
// `t = B * v`, `alpha * B^T * t`, `alpha * t_k^2`, and `d_i * v_i^2` strictly
// normal (>= 2^-1010) and bounded (< 2^872 across any valid MatRef).
const SAFE_FIRST: u64 = (1023 - 150) << 52;
const SAFE_END: u64 = (1023 + 150) << 52;

/// Stack scratch threshold (in `f64` elements) for workspace-free convenience calls.
const STACK_SCRATCH_LEN: usize = 64;

/// Cancellation threshold above which `fast_quad_form` replays the exact fixed-point reduction.
const MAX_FAST_QUAD_CANCEL: f64 = 32.0;

/// Maximum certified intra-row Wilkinson error bound (in units of `u = 2^-53`) accepted by
/// `fast_quad_form` before falling back to `exact_quad_form` (`2^14 * u = 2^-39 < 2e-12`).
const MAX_FAST_ROW_ERR_UNITS: f64 = 16_384.0;

/// Number of 64-bit limbs for an exact row dot product `S_k = (B * v)_k` in units of `2^-2148`.
///
/// Each binary64 factor has magnitude `< 2^2098` in units of `2^-1074`, so summing `< 2^64`
/// pairwise products stays strictly below `2^(2*2098 + 64) = 2^4260 < 2^(67*64)`.
const ROW_WORDS: usize = 67;

/// Number of 64-bit limbs for the exact 5-factor quadratic accumulator in units of `2^-5370`.
///
/// Each `alpha * S_k^2` has magnitude `< 2^(2098 + 2*4260) = 2^10618` units of `2^-5370`, so
/// summing `< 2^64` rows plus `< 2^64` diagonal terms stays below `2^10683 < 2^(168*64)`.
const TOTAL_WORDS: usize = 168;
const TOTAL_UNIT: i32 = -5 * 1074;

#[derive(Debug, Clone, Copy, PartialEq)]
enum DiagKind<'a> {
    Scalar(f64),
    Vector(&'a [f64]),
}

#[inline]
fn in_safe_range(v: f64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(SAFE_FIRST) < SAFE_END - SAFE_FIRST)
}

fn safe_slice(name: &str, values: &[f64]) -> Result<bool> {
    let safe = values.iter().fold(true, |ok, &x| ok & in_safe_range(x));
    if !safe {
        validate_finite_slice_named(name, values)?;
    }
    Ok(safe)
}

fn safe_matrix(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if a.is_empty() {
        return Ok(true);
    }
    if let Some(flat) = a.try_as_col_major_slice() {
        return safe_slice(name, flat);
    }
    if let Some(flat) = a.try_as_row_major_slice() {
        let safe = flat.iter().fold(true, |ok, &x| ok & in_safe_range(x));
        if !safe {
            validate_finite_mat_named(name, a)?;
        }
        return Ok(safe);
    }
    let (nrows, ncols) = a.shape();
    let cols = if a.col_stride() == 0 { 1 } else { ncols };
    let rows = if a.row_stride() == 0 { 1 } else { nrows };
    let mut safe = true;
    for j in 0..cols {
        for i in 0..rows {
            let x = a[(i, j)];
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * nrows + i,
                });
            }
            safe &= in_safe_range(x);
        }
    }
    Ok(safe)
}

#[inline(always)]
fn sum_squares_4way(x: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (chunks, rem) = x.as_chunks::<4>();
    for c in chunks {
        s0 = c[0].mul_add(c[0], s0);
        s1 = c[1].mul_add(c[1], s1);
        s2 = c[2].mul_add(c[2], s2);
        s3 = c[3].mul_add(c[3], s3);
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        tail = v.mul_add(v, tail);
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

#[inline(always)]
fn signed_and_abs_dot_4way(row: &[f64], v: &[f64]) -> (f64, f64) {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let (cr, rr) = row.as_chunks::<4>();
    let (cv, rv) = v.as_chunks::<4>();
    for (ra, va) in cr.iter().zip(cv) {
        s0 = ra[0].mul_add(va[0], s0);
        s1 = ra[1].mul_add(va[1], s1);
        s2 = ra[2].mul_add(va[2], s2);
        s3 = ra[3].mul_add(va[3], s3);
        m0 = ra[0].abs().mul_add(va[0].abs(), m0);
        m1 = ra[1].abs().mul_add(va[1].abs(), m1);
        m2 = ra[2].abs().mul_add(va[2].abs(), m2);
        m3 = ra[3].abs().mul_add(va[3].abs(), m3);
    }
    let mut s_tail = 0.0_f64;
    let mut m_tail = 0.0_f64;
    for (&x, &y) in rr.iter().zip(rv) {
        s_tail = x.mul_add(y, s_tail);
        m_tail = x.abs().mul_add(y.abs(), m_tail);
    }
    (
        ((s0 + s1) + (s2 + s3)) + s_tail,
        ((m0 + m1) + (m2 + m3)) + m_tail,
    )
}

#[inline(always)]
fn accumulate_col_strip_4way(vj: f64, col: &[f64], t_strip: &mut [f64], r_strip: &mut [f64]) {
    let vj_abs = vj.abs();
    let (cc, rc) = col.as_chunks::<4>();
    let (ct, rt) = t_strip.as_chunks_mut::<4>();
    let (cr, rr) = r_strip.as_chunks_mut::<4>();
    for ((ca, ta), ra) in cc.iter().zip(ct).zip(cr) {
        ta[0] = vj.mul_add(ca[0], ta[0]);
        ta[1] = vj.mul_add(ca[1], ta[1]);
        ta[2] = vj.mul_add(ca[2], ta[2]);
        ta[3] = vj.mul_add(ca[3], ta[3]);
        ra[0] = vj_abs.mul_add(ca[0].abs(), ra[0]);
        ra[1] = vj_abs.mul_add(ca[1].abs(), ra[1]);
        ra[2] = vj_abs.mul_add(ca[2].abs(), ra[2]);
        ra[3] = vj_abs.mul_add(ca[3].abs(), ra[3]);
    }
    for ((&c, t), r) in rc.iter().zip(rt).zip(rr) {
        *t = vj.mul_add(c, *t);
        *r = vj_abs.mul_add(c.abs(), *r);
    }
}

#[inline]
fn weighted_squares_4way(d: &[f64], v: &[f64]) -> (f64, f64) {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut a0 = 0.0_f64;
    let mut a1 = 0.0_f64;
    let mut a2 = 0.0_f64;
    let mut a3 = 0.0_f64;

    let (cd, rem_d) = d.as_chunks::<4>();
    let (cv, rem_v) = v.as_chunks::<4>();
    for (dk, vk) in cd.iter().zip(cv) {
        let q0 = vk[0] * vk[0];
        let q1 = vk[1] * vk[1];
        let q2 = vk[2] * vk[2];
        let q3 = vk[3] * vk[3];
        s0 = dk[0].mul_add(q0, s0);
        s1 = dk[1].mul_add(q1, s1);
        s2 = dk[2].mul_add(q2, s2);
        s3 = dk[3].mul_add(q3, s3);
        a0 = dk[0].abs().mul_add(q0, a0);
        a1 = dk[1].abs().mul_add(q1, a1);
        a2 = dk[2].abs().mul_add(q2, a2);
        a3 = dk[3].abs().mul_add(q3, a3);
    }
    let mut s_tail = 0.0_f64;
    let mut a_tail = 0.0_f64;
    for (&di, &vi) in rem_d.iter().zip(rem_v) {
        let q = vi * vi;
        s_tail = di.mul_add(q, s_tail);
        a_tail = di.abs().mul_add(q, a_tail);
    }
    (
        ((s0 + s1) + (s2 + s3)) + s_tail,
        ((a0 + a1) + (a2 + a3)) + a_tail,
    )
}

#[inline]
fn integer_parts(bits: u64) -> (u64, usize) {
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1_u64 << 52) - 1);
    (
        fraction | (u64::from(exponent != 0) << 52),
        exponent.saturating_sub(1),
    )
}

fn add_shifted_words(limbs: &mut [u64], words: &[u64], bit_off: usize) {
    let mut top = words.len();
    while top > 0 && words[top - 1] == 0 {
        top -= 1;
    }
    if top == 0 {
        return;
    }
    let w = bit_off / 64;
    let b = bit_off % 64;
    let mut carry = 0_u128;
    let mut prev_hi = 0_u64;
    for (idx, &word) in words[..top].iter().enumerate() {
        let shifted = if b == 0 {
            word
        } else {
            let s = (word << b) | prev_hi;
            prev_hi = word >> (64 - b);
            s
        };
        let sum = u128::from(limbs[w + idx]) + u128::from(shifted) + carry;
        limbs[w + idx] = sum as u64;
        carry = sum >> 64;
    }
    let mut dst = w + top;
    let mut rem = u128::from(prev_hi) + carry;
    while rem != 0 {
        let sum = u128::from(limbs[dst]) + rem;
        limbs[dst] = sum as u64;
        rem = sum >> 64;
        dst += 1;
    }
}

fn difference_words<const N: usize>(
    pos: &[u64; N],
    neg: &[u64; N],
) -> Option<([u64; N], u64, usize)> {
    let (large, small, sign) = match pos.iter().rev().cmp(neg.iter().rev()) {
        Ordering::Equal => return None,
        Ordering::Greater => (pos, neg, 0),
        Ordering::Less => (neg, pos, 1_u64 << 63),
    };
    let mut mag = [0_u64; N];
    let mut borrow = 0_u64;
    let mut msb = 0_usize;
    for i in 0..N {
        let (d, b1) = large[i].overflowing_sub(small[i]);
        let (v, b2) = d.overflowing_sub(borrow);
        mag[i] = v;
        borrow = u64::from(b1 || b2);
        if v != 0 {
            msb = 64 * i + 63 - v.leading_zeros() as usize;
        }
    }
    Some((mag, sign, msb))
}

#[inline]
fn extract_bits_53(mag: &[u64], shift: usize) -> u64 {
    let w = shift / 64;
    let b = shift % 64;
    let raw = if b <= 11 {
        mag[w] >> b
    } else {
        (mag[w] >> b) | (mag[w + 1] << (64 - b))
    };
    raw & ((1_u64 << 53) - 1)
}

#[inline]
fn get_bit(mag: &[u64], pos: usize) -> bool {
    ((mag[pos / 64] >> (pos % 64)) & 1) != 0
}

#[inline]
fn has_any_bit_below(mag: &[u64], limit: usize) -> bool {
    let w = limit / 64;
    let b = limit % 64;
    if mag[..w].iter().any(|&limb| limb != 0) {
        return true;
    }
    b > 0 && (mag[w] & ((1_u64 << b) - 1)) != 0
}

fn round_fixed_binary64(mag: &[u64], sign: u64, msb: usize, unit: i32) -> f64 {
    let exponent = msb as i32 + unit;
    if exponent > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    let shift = msb.saturating_sub(52).max((-1074 - unit) as usize);
    let mut sig = extract_bits_53(mag, shift);
    let halfway = shift > 0 && get_bit(mag, shift - 1);
    let sticky = shift > 1 && has_any_bit_below(mag, shift - 1);
    sig += u64::from(halfway && (sticky || (sig & 1) == 1));
    let exp = (exponent + 1022).max(0) as u64;
    f64::from_bits(sign | ((exp << 52) + sig))
}

fn scratch_budget_bytes(b: MatRef<'_, f64>) -> Result<usize> {
    let t_len = b.nrows();
    if t_len == 0 || b.ncols() == 0 {
        return Ok(0);
    }
    let f64_bytes = Workspace::bytes_for::<f64>(t_len);
    let total = if t_len <= STACK_SCRATCH_LEN {
        f64_bytes
    } else {
        f64_bytes.and_then(|m_bytes| {
            Workspace::bytes_for::<u32>(t_len).and_then(|e_bytes| {
                m_bytes
                    .checked_add(e_bytes)
                    .filter(|&sum| sum <= isize::MAX as usize)
                    .ok_or(Error::AllocationFailed {
                        bytes: usize::MAX,
                        align: 64,
                    })
            })
        })
    };
    total.map_err(|_| Error::InvalidInput {
        detail: "LowRankPlusDiag factor row count exceeds maximum addressable scratch size"
            .to_owned(),
    })
}

/// Zero-copy symmetric `N × N` low-rank-plus-diagonal linear operator
/// `H = alpha * B^T * B + diag(d)`, where `B` has shape `T × N`.
///
/// Applies `H * v` and evaluates `v^T * H * v` in `O(T * N)` time and `O(T)` scratch space
/// without materializing the `N × N` dense matrix. Supports arbitrary strided layouts for `B`
/// (column-major, row-major, transposed, or submatrix views) and either a scalar diagonal
/// `d * I` ([`Self::with_scalar_diag`]) or a coordinate-wise diagonal vector `diag(d)`
/// ([`Self::with_diag`]).
///
/// # Examples
///
/// ```
/// use linearspan_blas::LowRankPlusDiag;
/// use linearspan_core::{MatRef, Workspace};
///
/// // B is 2 x 3 (T = 2, N = 3), H = 0.5 * B^T * B + diag([1.0, 2.0, 3.0]).
/// let b = MatRef::from_row_major_slice(&[1.0, 2.0, -1.0, 0.0, 1.0, 2.0], 2, 3)?;
/// let diag = [1.0, 2.0, 3.0];
/// let op = LowRankPlusDiag::with_diag(0.5, b, &diag)?;
///
/// let v = [2.0, -1.0, 1.0];
/// let mut out = [0.0; 3];
/// let mut ws = Workspace::with_capacity_bytes(op.workspace_bytes())?;
/// op.matvec_into(&v, &mut out, &mut ws)?;
/// let q = op.quad_form_with_workspace(&v, &mut ws)?;
/// assert_eq!(out, [1.5, -2.5, 4.5]);
/// assert!((q - 10.0).abs() <= 1e-14);
/// # Ok::<(), linearspan_core::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LowRankPlusDiag<'a> {
    alpha: f64,
    b: MatRef<'a, f64>,
    diag: DiagKind<'a>,
    ws_bytes: usize,
    safe_op: bool,
}

impl<'a> LowRankPlusDiag<'a> {
    /// Construct the symmetric `N × N` operator `H = alpha * B^T * B + diag * I_N` for a
    /// `T × N` factor matrix `b` and scalar diagonal multiplier `diag`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `b`'s logical byte count or `T`-element scratch size
    /// overflows addressable limits, or [`Error::NonFiniteInput`] if `alpha`, `diag`, or any
    /// entry of `b` is `NaN` or infinite (reporting deterministic column-major indices for `b`).
    pub fn with_scalar_diag(alpha: f64, b: MatRef<'a, f64>, diag: f64) -> Result<Self> {
        check_factor_size(b)?;
        let ws_bytes = scratch_budget_bytes(b)?;
        let safe_alpha = safe_slice("alpha", &[alpha])?;
        let safe_diag = safe_slice("diag", &[diag])?;
        let safe_b = safe_matrix("b", b)?;
        Ok(Self {
            alpha,
            b,
            diag: DiagKind::Scalar(diag),
            ws_bytes,
            safe_op: safe_alpha && safe_diag && safe_b,
        })
    }

    /// Construct the symmetric `N × N` operator `H = alpha * B^T * B + diag(d)` for a `T × N`
    /// factor matrix `b` and coordinate-wise diagonal slice `diag` of length `N`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `diag.len() != b.ncols()`,
    /// [`Error::InvalidInput`] if `b`'s logical byte count or `T`-element scratch size overflows
    /// addressable limits, or [`Error::NonFiniteInput`] if `alpha`, any entry of `diag`, or any
    /// entry of `b` is `NaN` or infinite.
    pub fn with_diag(alpha: f64, b: MatRef<'a, f64>, diag: &'a [f64]) -> Result<Self> {
        if diag.len() != b.ncols() {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag diag length".to_owned(),
                expected: b.ncols(),
                actual: diag.len(),
            });
        }
        check_factor_size(b)?;
        let ws_bytes = scratch_budget_bytes(b)?;
        let safe_alpha = safe_slice("alpha", &[alpha])?;
        let safe_diag = safe_slice("diag", diag)?;
        let safe_b = safe_matrix("b", b)?;
        Ok(Self {
            alpha,
            b,
            diag: DiagKind::Vector(diag),
            ws_bytes,
            safe_op: safe_alpha && safe_diag && safe_b,
        })
    }

    /// Return the symmetric operator dimension `N = b.ncols()`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.b.ncols()
    }

    /// Return the low-rank factor row dimension `T = b.nrows()`.
    #[inline]
    #[must_use]
    pub const fn rank_dim(&self) -> usize {
        self.b.nrows()
    }

    /// Return the scalar weight `alpha` on `B^T * B`.
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Return the borrowed `T × N` factor matrix `B`.
    #[inline]
    #[must_use]
    pub const fn factor(&self) -> MatRef<'a, f64> {
        self.b
    }

    /// Return the 64-byte aligned [`Workspace`] capacity in bytes required by
    /// [`Self::matvec_into`] and [`Self::quad_form_with_workspace`] (`O(T)` scratch for
    /// `t = B * v`, or `0` when `T == 0` or `N == 0`).
    #[inline]
    #[must_use]
    pub const fn workspace_bytes(&self) -> usize {
        self.ws_bytes
    }

    #[inline]
    fn diag_at(&self, index: usize) -> f64 {
        match self.diag {
            DiagKind::Scalar(d) => d,
            DiagKind::Vector(d) => d[index],
        }
    }

    /// Compute `out <- (alpha * B^T * B + diag(d)) * v` in `O(T * N)` time using `ws` for the
    /// `T`-element intermediate `B * v` (`0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes).
    ///
    /// Pre-existing entries in `out` (including `NaN` or infinite values in uninitialized
    /// buffers) are overwritten without reading old output values. Errors leave `out` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()` or
    /// `out.len() != self.dim()`, [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite
    /// values, [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if an output component overflows `f64::MAX` or a nonzero
    /// output component underflows to `0.0`.
    pub fn matvec_into(&self, v: &[f64], out: &mut [f64], ws: &mut Workspace) -> Result<()> {
        let n = self.dim();
        if v.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::matvec input vector length".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if out.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::matvec output vector length".to_owned(),
                expected: n,
                actual: out.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let safe_v = safe_slice("v", v)?;
        if self.safe_op && safe_v {
            if self.alpha == 0.0 || self.b.nrows() == 0 {
                self.write_diag_mul(v, out);
                return Ok(());
            }
            let (t_buf, _) = ws.try_alloc::<f64>(self.b.nrows())?;
            return self.fast_matvec_with_scratch(v, out, t_buf);
        }
        if self.ws_bytes > 0 && self.alpha != 0.0 {
            ws.preallocate(self.ws_bytes)?;
        }
        self.exact_matvec(v, out, Some(ws))
    }

    /// Compute `y = (alpha * B^T * B + diag(d)) * v` in `O(T * N)` time, returning a newly
    /// allocated 64-byte aligned [`Col<f64>`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if allocation fails, or [`Error::NumericalInstability`] if an
    /// output component overflows `f64::MAX` or a nonzero output component underflows to `0.0`.
    pub fn matvec(&self, v: &[f64]) -> Result<Col<f64>> {
        let n = self.dim();
        if v.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::matvec input vector length".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if n == 0 {
            return Col::try_zeros(0);
        }
        let safe_v = safe_slice("v", v)?;
        let mut out = Col::<f64>::try_zeros(n)?;
        let t_len = self.b.nrows();
        if self.safe_op && safe_v {
            if self.alpha == 0.0 || t_len == 0 {
                self.write_diag_mul(v, out.as_mut_slice());
                return Ok(out);
            }
            if t_len <= STACK_SCRATCH_LEN {
                let mut stack_t = [0.0_f64; STACK_SCRATCH_LEN];
                self.fast_matvec_with_scratch(v, out.as_mut_slice(), &mut stack_t[..t_len])?;
                return Ok(out);
            }
            let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
            let (t_buf, _) = ws.scope().try_alloc::<f64>(t_len)?;
            self.fast_matvec_with_scratch(v, out.as_mut_slice(), t_buf)?;
            return Ok(out);
        }
        if t_len <= STACK_SCRATCH_LEN || self.alpha == 0.0 {
            self.exact_matvec(v, out.as_mut_slice(), None)?;
        } else {
            let mut ws = Workspace::with_capacity_bytes(self.ws_bytes)?;
            self.exact_matvec(v, out.as_mut_slice(), Some(&mut ws))?;
        }
        Ok(out)
    }

    /// Compute the symmetric quadratic form
    /// `v^T * (alpha * B^T * B + diag(d)) * v = alpha * ||B * v||_2^2 + sum_i d_i * v_i^2`
    /// in `O(T * N)` time using `ws` (`0` heap allocations once `ws` holds at least
    /// [`Self::workspace_bytes`] bytes).
    ///
    /// Automatically falls back to an exact fixed-point reduction on the stack whenever extreme
    /// magnitudes or mixed-sign cancellation could distort floating-point intermediates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite values,
    /// [`Error::AllocationFailed`] if `ws` cannot reserve scratch space, or
    /// [`Error::NumericalInstability`] if the result overflows `f64::MAX` or a nonzero quadratic
    /// form rounds to `0.0`.
    pub fn quad_form_with_workspace(&self, v: &[f64], ws: &mut Workspace) -> Result<f64> {
        let _ = ws;
        self.quad_form(v)
    }

    /// Compute the symmetric quadratic form
    /// `v^T * (alpha * B^T * B + diag(d)) * v = alpha * ||B * v||_2^2 + sum_i d_i * v_i^2`
    /// in `O(T * N)` time without requiring a caller-supplied [`Workspace`].
    ///
    /// Streams 64-row stack strips on the fast path and fixed stack limbs on the exact fallback,
    /// performing `0` heap allocations across all factor dimensions `T`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if `v.len() != self.dim()`,
    /// [`Error::NonFiniteInput`] if `v` contains `NaN` or infinite values, or
    /// [`Error::NumericalInstability`] if the result overflows `f64::MAX` or a nonzero quadratic
    /// form rounds to `0.0`.
    pub fn quad_form(&self, v: &[f64]) -> Result<f64> {
        let n = self.dim();
        if v.len() != n {
            return Err(Error::DimensionMismatch {
                context: "LowRankPlusDiag::quad_form vector length".to_owned(),
                expected: n,
                actual: v.len(),
            });
        }
        if n == 0 {
            return Ok(0.0);
        }
        let safe_v = safe_slice("v", v)?;
        if !(self.safe_op && safe_v) {
            return self.exact_quad_form(v);
        }
        self.fast_quad_form(v)
    }

    #[inline]
    fn write_diag_mul(&self, v: &[f64], out: &mut [f64]) {
        match self.diag {
            DiagKind::Scalar(0.0) => out.fill(0.0),
            DiagKind::Scalar(d) => {
                for (slot, &vi) in out.iter_mut().zip(v) {
                    *slot = d * vi;
                }
            }
            DiagKind::Vector(diag) => {
                for ((slot, &di), &vi) in out.iter_mut().zip(diag).zip(v) {
                    *slot = di * vi;
                }
            }
        }
    }

    fn fast_matvec_with_scratch(
        &self,
        v: &[f64],
        out: &mut [f64],
        t_buf: &mut [f64],
    ) -> Result<()> {
        gemv_panel_into(0.0, t_buf, 1.0, self.b, v)?;
        match self.diag {
            DiagKind::Scalar(0.0) => {
                gemv_panel_into(0.0, out, self.alpha, self.b.transpose(), t_buf)
            }
            DiagKind::Scalar(d) => {
                for (slot, &vi) in out.iter_mut().zip(v) {
                    *slot = d * vi;
                }
                gemv_panel_into(1.0, out, self.alpha, self.b.transpose(), t_buf)
            }
            DiagKind::Vector(diag) => {
                for ((slot, &di), &vi) in out.iter_mut().zip(diag).zip(v) {
                    *slot = di * vi;
                }
                gemv_panel_into(1.0, out, self.alpha, self.b.transpose(), t_buf)
            }
        }
    }

    fn fast_quad_form(&self, v: &[f64]) -> Result<f64> {
        let n = self.dim();
        let t_len = self.b.nrows();
        let active_lr = self.alpha != 0.0 && t_len > 0;

        let (signed, abs_total, sum_rt, sum_r2) = with_fma(
            #[inline(always)]
            || {
                let (sum_t2, sum_rt, sum_r2) = if !active_lr {
                    (0.0, 0.0, 0.0)
                } else if let Some((data, ld)) = self.b.try_strided_row_major() {
                    let mut t2 = 0.0_f64;
                    let mut rt = 0.0_f64;
                    let mut r2 = 0.0_f64;
                    for k in 0..t_len {
                        let row = &data[k * ld..k * ld + n];
                        let (tk, rk) = signed_and_abs_dot_4way(row, v);
                        t2 = tk.mul_add(tk, t2);
                        rt = rk.mul_add(tk.abs(), rt);
                        r2 = rk.mul_add(rk, r2);
                    }
                    (t2, rt, r2)
                } else if let Some((data, ld)) = self.b.try_strided_col_major() {
                    let mut t2 = 0.0_f64;
                    let mut rt = 0.0_f64;
                    let mut r2 = 0.0_f64;
                    for k0 in (0..t_len).step_by(STACK_SCRATCH_LEN) {
                        let len = (t_len - k0).min(STACK_SCRATCH_LEN);
                        let mut t_strip = [0.0_f64; STACK_SCRATCH_LEN];
                        let mut r_strip = [0.0_f64; STACK_SCRATCH_LEN];
                        for (j, &vj) in v.iter().enumerate() {
                            if vj != 0.0 {
                                let base = j * ld + k0;
                                accumulate_col_strip_4way(
                                    vj,
                                    &data[base..base + len],
                                    &mut t_strip[..len],
                                    &mut r_strip[..len],
                                );
                            }
                        }
                        t2 += sum_squares_4way(&t_strip[..len]);
                        for (&tk, &rk) in t_strip[..len].iter().zip(&r_strip[..len]) {
                            rt = rk.mul_add(tk.abs(), rt);
                            r2 = rk.mul_add(rk, r2);
                        }
                    }
                    (t2, rt, r2)
                } else {
                    let mut t2 = 0.0_f64;
                    let mut rt = 0.0_f64;
                    let mut r2 = 0.0_f64;
                    for k in 0..t_len {
                        let mut tk = 0.0_f64;
                        let mut rk = 0.0_f64;
                        for (j, &vj) in v.iter().enumerate() {
                            if vj != 0.0 {
                                let bkj = self.b[(k, j)];
                                tk = bkj.mul_add(vj, tk);
                                rk = bkj.abs().mul_add(vj.abs(), rk);
                            }
                        }
                        t2 = tk.mul_add(tk, t2);
                        rt = rk.mul_add(tk.abs(), rt);
                        r2 = rk.mul_add(rk, r2);
                    }
                    (t2, rt, r2)
                };

                let lr_signed = self.alpha * sum_t2;
                let lr_abs = lr_signed.abs();
                let (diag_signed, diag_abs) = match self.diag {
                    DiagKind::Scalar(0.0) => (0.0, 0.0),
                    DiagKind::Scalar(d) => {
                        let sq = sum_squares_4way(v);
                        let val = d * sq;
                        (val, val.abs())
                    }
                    DiagKind::Vector(d) => weighted_squares_4way(d, v),
                };
                (lr_signed + diag_signed, lr_abs + diag_abs, sum_rt, sum_r2)
            },
        );

        if !signed.is_finite() || !abs_total.is_finite() {
            return self.exact_quad_form(v);
        }

        if signed == 0.0 {
            if abs_total == 0.0 && sum_r2 == 0.0 {
                return Ok(0.0);
            }
            return self.exact_quad_form(v);
        }

        if abs_total > MAX_FAST_QUAD_CANCEL * signed.abs() {
            return self.exact_quad_form(v);
        }

        if active_lr {
            let steps = (if self.b.is_row_major() {
                n / 4 + 4
            } else {
                n + 2
            }) as f64;
            let u = 0.5 * f64::EPSILON;
            let row_err_units = self.alpha.abs() * steps * (2.0 * sum_rt + (steps * u) * sum_r2);
            if !row_err_units.is_finite() || row_err_units > MAX_FAST_ROW_ERR_UNITS * signed.abs() {
                return self.exact_quad_form(v);
            }
        }

        Ok(signed)
    }

    #[cold]
    fn exact_matvec(&self, v: &[f64], out: &mut [f64], ws: Option<&mut Workspace>) -> Result<()> {
        let n = self.dim();
        let t_len = self.b.nrows();
        if self.alpha == 0.0 || t_len == 0 {
            match self.diag {
                DiagKind::Scalar(0.0) => {
                    out.fill(0.0);
                    return Ok(());
                }
                DiagKind::Scalar(d) => {
                    for &vi in v {
                        let p = d * vi;
                        if !p.is_finite() || (vi != 0.0 && p == 0.0) {
                            return Err(Error::NumericalInstability {
                                detail: "LowRankPlusDiag::matvec diagonal entry outside f64 range"
                                    .to_owned(),
                            });
                        }
                    }
                    for (slot, &vi) in out.iter_mut().zip(v) {
                        *slot = d * vi;
                    }
                    return Ok(());
                }
                DiagKind::Vector(diag) => {
                    for (&di, &vi) in diag.iter().zip(v) {
                        let p = di * vi;
                        if !p.is_finite() || (di != 0.0 && vi != 0.0 && p == 0.0) {
                            return Err(Error::NumericalInstability {
                                detail: "LowRankPlusDiag::matvec diagonal entry outside f64 range"
                                    .to_owned(),
                            });
                        }
                    }
                    for ((slot, &di), &vi) in out.iter_mut().zip(diag).zip(v) {
                        *slot = di * vi;
                    }
                    return Ok(());
                }
            }
        }

        if t_len <= STACK_SCRATCH_LEN {
            let mut m_arr = [0.0_f64; STACK_SCRATCH_LEN];
            let mut e_arr = [0_i32; STACK_SCRATCH_LEN];
            for k in 0..t_len {
                let (mk, ek) = scaled_triple_sum((0..n).map(|j| [self.b[(k, j)], v[j], 1.0]))?;
                m_arr[k] = mk;
                e_arr[k] = ek;
            }
            for commit in [false, true] {
                for (i, &vi) in v.iter().enumerate() {
                    let di = self.diag_at(i);
                    let lr = (0..t_len).map(|k| ([self.alpha, self.b[(k, i)], m_arr[k]], e_arr[k]));
                    let yi =
                        sum_scaled_triple_products(lr.chain(core::iter::once(([di, vi, 1.0], 0))))?;
                    if commit {
                        out[i] = yi;
                    }
                }
            }
            return Ok(());
        }

        let Some(ws) = ws else {
            return Err(Error::AllocationFailed {
                bytes: self.ws_bytes,
                align: 64,
            });
        };

        // First try storing all scaled row products in the single O(T) f64 scratch slice around
        // the first nonzero row exponent (covers a 2045-binade window with zero extra storage).
        let mut anchor_e: Option<i32> = None;
        let mut wide_span = false;
        {
            let (t_buf, _) = ws.try_alloc::<f64>(t_len)?;
            for (k, slot) in t_buf.iter_mut().enumerate() {
                let (mk, ek) = scaled_triple_sum((0..n).map(|j| [self.b[(k, j)], v[j], 1.0]))?;
                if mk == 0.0 {
                    *slot = 0.0;
                    continue;
                }
                let anchor = *anchor_e.get_or_insert(ek);
                let rel = ek - anchor;
                if !(-1022..=1023).contains(&rel) {
                    wide_span = true;
                    break;
                }
                *slot = scale_by_pow2_exp(mk, rel);
            }
            if !wide_span {
                let shift = anchor_e.unwrap_or(0);
                for commit in [false, true] {
                    for (i, &vi) in v.iter().enumerate() {
                        let di = self.diag_at(i);
                        let lr =
                            (0..t_len).map(|k| ([self.alpha, self.b[(k, i)], t_buf[k]], shift));
                        let yi = sum_scaled_triple_products(
                            lr.chain(core::iter::once(([di, vi, 1.0], 0))),
                        )?;
                        if commit {
                            out[i] = yi;
                        }
                    }
                }
                return Ok(());
            }
        }

        // Ultra-wide multi-row span (> 2^1022 across > 64 rows): keep separate mantissa and exponent slices
        // inside the pre-computed `self.ws_bytes` budget (`bytes_for::<f64>(T) + bytes_for::<u32>(T)`).
        let frame = ws.try_scope(self.ws_bytes)?;
        let (m_buf, frame) = frame.try_alloc::<f64>(t_len)?;
        let (e_buf, _) = frame.try_alloc::<u32>(t_len)?;
        for k in 0..t_len {
            let (mk, ek) = scaled_triple_sum((0..n).map(|j| [self.b[(k, j)], v[j], 1.0]))?;
            m_buf[k] = mk;
            e_buf[k] = ek as u32;
        }
        for commit in [false, true] {
            for (i, &vi) in v.iter().enumerate() {
                let di = self.diag_at(i);
                let lr =
                    (0..t_len).map(|k| ([self.alpha, self.b[(k, i)], m_buf[k]], e_buf[k] as i32));
                let yi =
                    sum_scaled_triple_products(lr.chain(core::iter::once(([di, vi, 1.0], 0))))?;
                if commit {
                    out[i] = yi;
                }
            }
        }
        Ok(())
    }

    /// Exact `O(T * N)` fixed-point evaluation of `alpha * sum_k (B * v)_k^2 + sum_i d_i * v_i^2`
    /// in units of `2^-5370`, using fixed stack storage (`0` heap allocations) and rounding once
    /// to IEEE-754 binary64 round-to-nearest-even.
    #[cold]
    fn exact_quad_form(&self, v: &[f64]) -> Result<f64> {
        let n = self.dim();
        let t_len = self.b.nrows();
        let mut total_pos = [0_u64; TOTAL_WORDS];
        let mut total_neg = [0_u64; TOTAL_WORDS];

        if self.alpha != 0.0 && t_len > 0 {
            let a_bits = self.alpha.to_bits();
            let a_neg = (a_bits >> 63) != 0;
            let (sig_a, sh_a) = integer_parts(a_bits);
            let dst_limbs = if a_neg {
                &mut total_neg
            } else {
                &mut total_pos
            };

            let mut row_pos = [0_u64; ROW_WORDS];
            let mut row_neg = [0_u64; ROW_WORDS];
            let mut sq = [0_u64; 2 * ROW_WORDS + 1];

            for k in 0..t_len {
                row_pos.fill(0);
                row_neg.fill(0);
                for (j, &vj) in v.iter().enumerate().take(n) {
                    if vj == 0.0 {
                        continue;
                    }
                    let bkj = self.b[(k, j)];
                    if bkj == 0.0 {
                        continue;
                    }
                    let bb = bkj.to_bits();
                    let vb = vj.to_bits();
                    let (sb, shb) = integer_parts(bb);
                    let (sv, shv) = integer_parts(vb);
                    let prod = u128::from(sb) * u128::from(sv);
                    let words = [prod as u64, (prod >> 64) as u64];
                    let row_limbs = if ((bb ^ vb) >> 63) != 0 {
                        &mut row_neg
                    } else {
                        &mut row_pos
                    };
                    add_shifted_words(row_limbs, &words, shb + shv);
                }

                let Some((mag, _, msb)) = difference_words(&row_pos, &row_neg) else {
                    continue;
                };
                let hi_word = msb / 64;
                let mut lo_word = 0_usize;
                while lo_word < hi_word && mag[lo_word] == 0 {
                    lo_word += 1;
                }
                let active = &mag[lo_word..=hi_word];
                let len = active.len();
                let sq_len = 2 * len;
                sq[..=sq_len].fill(0);

                for (p, &ap_u64) in active.iter().enumerate() {
                    if ap_u64 == 0 {
                        continue;
                    }
                    let ap = u128::from(ap_u64);
                    let mut carry = 0_u128;
                    for (q, &aq_u64) in active.iter().enumerate() {
                        let acc = ap * u128::from(aq_u64) + u128::from(sq[p + q]) + carry;
                        sq[p + q] = acc as u64;
                        carry = acc >> 64;
                    }
                    sq[p + len] = carry as u64;
                }

                let mut mul_carry = 0_u128;
                for word in &mut sq[..sq_len] {
                    let acc = u128::from(*word) * u128::from(sig_a) + mul_carry;
                    *word = acc as u64;
                    mul_carry = acc >> 64;
                }
                sq[sq_len] = mul_carry as u64;
                add_shifted_words(dst_limbs, &sq[..=sq_len], 128 * lo_word + sh_a);
            }
        }

        for (i, &vi) in v.iter().enumerate() {
            if vi == 0.0 {
                continue;
            }
            let di = self.diag_at(i);
            if di == 0.0 {
                continue;
            }
            let db = di.to_bits();
            let vb = vi.to_bits();
            let (sd, shd) = integer_parts(db);
            let (sv, shv) = integer_parts(vb);
            let v_sq = u128::from(sv) * u128::from(sv);
            let w0 = v_sq as u64;
            let w1 = (v_sq >> 64) as u64;
            let p0 = u128::from(w0) * u128::from(sd);
            let p1 = u128::from(w1) * u128::from(sd) + (p0 >> 64);
            let words = [p0 as u64, p1 as u64, (p1 >> 64) as u64];
            let diag_limbs = if (db >> 63) != 0 {
                &mut total_neg
            } else {
                &mut total_pos
            };
            add_shifted_words(diag_limbs, &words, 2148 + shd + 2 * shv);
        }

        let Some((mag, sign, msb)) = difference_words(&total_pos, &total_neg) else {
            return Ok(0.0);
        };
        let value = round_fixed_binary64(&mag, sign, msb, TOTAL_UNIT);
        if value == 0.0 || !value.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "LowRankPlusDiag::quad_form is outside the representable f64 range"
                    .to_owned(),
            });
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Col, Error, Mat, MatRef, Par, Workspace, norm::scale_by_pow2_exp};

    use super::LowRankPlusDiag;
    use crate::{dot, gemv, quad_form, syrk_plus_diag_into};

    fn pow2(e: i32) -> f64 {
        scale_by_pow2_exp(1.0, e)
    }

    #[test]
    fn dense_parity_across_shapes_layouts_and_diagonals() {
        let shapes: &[(usize, usize)] = if cfg!(miri) {
            &[(1, 1), (3, 7), (7, 3)]
        } else {
            &[(1, 1), (1, 6), (3, 8), (5, 5), (9, 4), (67, 9)]
        };

        for &(t_len, n) in shapes {
            let b_cm = Mat::from_fn(t_len, n, |k, j| {
                ((k * 7 + j * 13 + 3) % 29) as f64 * 0.125 - 1.75
            });
            let b_rm = b_cm.to_row_major();

            // Padded strided view with poisoned NaNs outside the active submatrix.
            let mut padded_cm = Mat::from_fn(t_len + 2, n + 2, |_, _| f64::NAN);
            for j in 0..n {
                for k in 0..t_len {
                    padded_cm[(k + 1, j + 1)] = b_cm[(k, j)];
                }
            }
            let b_sub_cm = padded_cm.as_ref().submatrix(1, 1, t_len, n).unwrap();
            let padded_rm = padded_cm.to_row_major();
            let b_sub_rm = padded_rm.as_ref().submatrix(1, 1, t_len, n).unwrap();

            let v: Vec<f64> = (0..n)
                .map(|i| ((i * 11 + 5) % 19) as f64 * 0.25 - 2.0)
                .collect();
            let vec_diag: Vec<f64> = (0..n)
                .map(|i| ((i * 5 + 2) % 13) as f64 * 0.3 - 1.1)
                .collect();

            for alpha in [1.75, -0.625, 0.0] {
                let mut dense = Mat::<f64>::zeros(n, n);
                let mut dense_ws = Workspace::new();

                // 1. Vector diagonal parity across all 4 layouts of B.
                syrk_plus_diag_into(
                    dense.as_mut(),
                    &vec_diag,
                    alpha,
                    b_cm.as_ref(),
                    Par::Seq,
                    &mut dense_ws,
                )
                .unwrap();
                let want_mv = gemv(dense.as_ref(), &v).unwrap();
                let want_qf = quad_form(&v, dense.as_ref()).unwrap();

                for view in [b_cm.as_ref(), b_rm.as_ref(), b_sub_cm, b_sub_rm] {
                    let op = LowRankPlusDiag::with_diag(alpha, view, &vec_diag).unwrap();
                    assert_eq!(op.dim(), n);
                    assert_eq!(op.rank_dim(), t_len);
                    assert_eq!(op.alpha(), alpha);
                    assert_eq!(op.factor().shape(), (t_len, n));

                    let mut ws = Workspace::with_capacity_bytes(op.workspace_bytes()).unwrap();
                    let cap_before = ws.capacity_bytes();
                    let mut out = vec![f64::NAN; n];
                    op.matvec_into(&v, &mut out, &mut ws).unwrap();
                    assert_eq!(ws.capacity_bytes(), cap_before);

                    let got_alloc = op.matvec(&v).unwrap();
                    for i in 0..n {
                        assert!((out[i] - got_alloc[i]).abs() <= 1e-15);
                        let scale = want_mv[i].abs().max(1.0);
                        assert!(
                            (out[i] - want_mv[i]).abs() <= 1e-13 * scale,
                            "matvec mismatch at i={i}: got={} want={}",
                            out[i],
                            want_mv[i]
                        );
                    }

                    let qf_ws = op.quad_form_with_workspace(&v, &mut ws).unwrap();
                    let qf_direct = op.quad_form(&v).unwrap();
                    assert_eq!(ws.capacity_bytes(), cap_before);
                    assert_eq!(qf_ws.to_bits(), qf_direct.to_bits());
                    let q_scale = want_qf.abs().max(1.0);
                    assert!(
                        (qf_ws - want_qf).abs() <= 1e-13 * q_scale,
                        "quad_form mismatch: got={qf_ws} want={want_qf}"
                    );
                    let v_dot_hv = dot(&v, &out).unwrap();
                    assert!((qf_ws - v_dot_hv).abs() <= 1e-13 * q_scale);
                }

                // 2. Scalar diagonal parity across d = 0.0, positive, and negative.
                for d_scalar in [0.0, 2.25, -1.5] {
                    let scalar_vec = vec![d_scalar; n];
                    syrk_plus_diag_into(
                        dense.as_mut(),
                        &scalar_vec,
                        alpha,
                        b_cm.as_ref(),
                        Par::Seq,
                        &mut dense_ws,
                    )
                    .unwrap();
                    let want_mv = gemv(dense.as_ref(), &v).unwrap();
                    let want_qf = quad_form(&v, dense.as_ref()).unwrap();

                    for view in [b_cm.as_ref(), b_rm.as_ref(), b_sub_cm, b_sub_rm] {
                        let op = LowRankPlusDiag::with_scalar_diag(alpha, view, d_scalar).unwrap();
                        let mut ws = Workspace::with_capacity_bytes(op.workspace_bytes()).unwrap();
                        let mut out = vec![f64::INFINITY; n];
                        op.matvec_into(&v, &mut out, &mut ws).unwrap();
                        let got_alloc = op.matvec(&v).unwrap();
                        for i in 0..n {
                            assert_eq!(out[i].to_bits(), got_alloc[i].to_bits());
                            let scale = want_mv[i].abs().max(1.0);
                            assert!((out[i] - want_mv[i]).abs() <= 1e-13 * scale);
                        }
                        let qf = op.quad_form_with_workspace(&v, &mut ws).unwrap();
                        assert_eq!(qf.to_bits(), op.quad_form(&v).unwrap().to_bits());
                        assert!((qf - want_qf).abs() <= 1e-13 * want_qf.abs().max(1.0));
                    }
                }
            }
        }
    }

    #[test]
    fn edge_cases_zero_dims_zero_alpha_and_zero_diag() {
        let mut ws = Workspace::new();

        // N = 0 with T = 0, T = 5, and T = usize::MAX (empty 0-column view).
        for t_len in [0, 5, usize::MAX] {
            let empty_b = MatRef::from_strided_slice(&[], t_len, 0, 0, 0).unwrap();
            let op_s = LowRankPlusDiag::with_scalar_diag(2.0, empty_b, 3.0).unwrap();
            let op_v = LowRankPlusDiag::with_diag(2.0, empty_b, &[]).unwrap();
            for op in [op_s, op_v] {
                assert_eq!(op.dim(), 0);
                assert_eq!(op.rank_dim(), t_len);
                assert_eq!(op.workspace_bytes(), 0);
                let mut out: [f64; 0] = [];
                op.matvec_into(&[], &mut out, &mut ws).unwrap();
                assert_eq!(op.matvec(&[]).unwrap(), Col::zeros(0));
                assert_eq!(op.quad_form(&[]).unwrap(), 0.0);
                assert_eq!(op.quad_form_with_workspace(&[], &mut ws).unwrap(), 0.0);
            }
        }

        // T = 0, N = 4 (pure diagonal operator).
        let b_t0 = MatRef::from_col_major_slice(&[], 0, 4).unwrap();
        let diag = [-2.0, 0.0, 1.5, 4.0];
        let v = [3.0, -5.0, 2.0, -0.5];
        let op = LowRankPlusDiag::with_diag(7.0, b_t0, &diag).unwrap();
        assert_eq!(op.dim(), 4);
        assert_eq!(op.rank_dim(), 0);
        assert_eq!(op.workspace_bytes(), 0);
        let mut out = [f64::NAN; 4];
        op.matvec_into(&v, &mut out, &mut ws).unwrap();
        assert_eq!(out, [-6.0, 0.0, 3.0, -2.0]);
        assert_eq!(op.matvec(&v).unwrap().as_slice(), &[-6.0, 0.0, 3.0, -2.0]);
        // (-2)*9 + 0*25 + 1.5*4 + 4*0.25 = -18 + 6 + 1 = -11
        assert_eq!(op.quad_form(&v).unwrap(), -11.0);
        assert_eq!(op.quad_form_with_workspace(&v, &mut ws).unwrap(), -11.0);

        // Zero scalar diagonal + T = 0 overwrites NaN destination cleanly with zeros.
        let op_z = LowRankPlusDiag::with_scalar_diag(1.0, b_t0, 0.0).unwrap();
        out.fill(f64::NAN);
        op_z.matvec_into(&v, &mut out, &mut ws).unwrap();
        assert_eq!(out, [0.0; 4]);
        assert_eq!(op_z.quad_form(&v).unwrap(), 0.0);

        // Nullspace vector (B * v == 0 while v != 0 and diag == 0) returns exact 0.0.
        let b_null = MatRef::from_row_major_slice(&[1.0, -1.0], 1, 2).unwrap();
        let op_null = LowRankPlusDiag::with_scalar_diag(3.0, b_null, 0.0).unwrap();
        assert_eq!(op_null.quad_form(&[2.5, 2.5]).unwrap(), 0.0);
    }

    #[test]
    fn extreme_scales_and_subnormals_without_spurious_overflow_or_underflow() {
        let mut ws = Workspace::new();

        // 1. Intermediate (B v)_0 = 1e200 is finite, (B v)_0^2 = 1e400 overflows f64,
        //    but alpha = 1e-200 brings alpha * ||B v||^2 + d * ||v||^2 back to 1e200.
        let b1 = MatRef::from_row_major_slice(&[3.0, 4.0], 1, 2).unwrap();
        let op1 = LowRankPlusDiag::with_scalar_diag(1e-200, b1, 1e-200).unwrap();
        let v_hi = [1e200, 0.0];
        let q1 = op1.quad_form_with_workspace(&v_hi, &mut ws).unwrap();
        // 1e-200 * (3e200)^2 + 1e-200 * (1e200)^2 = 10 * 1e200 = 1e201
        assert!((q1 / 1e201 - 1.0).abs() <= 4.0 * f64::EPSILON);
        let y1 = op1.matvec(&v_hi).unwrap();
        // y[0] = 1e-200 * 9 * 1e200 + 1e-200 * 1e200 = 10.0, y[1] = 1e-200 * 12 * 1e200 = 12.0
        assert!((y1[0] - 10.0).abs() <= 4.0 * f64::EPSILON);
        assert!((y1[1] - 12.0).abs() <= 4.0 * f64::EPSILON);

        // 2. Intermediate (B v)_0 = 2^-800 squared is 2^-1600 (far below 2^-1074),
        //    rescued by alpha = 2^1000 -> exact 2^-600.
        let b2_data = [pow2(-400)];
        let b2 = MatRef::from_col_major_slice(&b2_data, 1, 1).unwrap();
        let op2 = LowRankPlusDiag::with_scalar_diag(pow2(1000), b2, 0.0).unwrap();
        assert_eq!(op2.quad_form(&[pow2(-400)]).unwrap(), pow2(-600));
        assert_eq!(op2.matvec(&[pow2(-400)]).unwrap()[0], pow2(-200));

        // 3. Intermediate (B v)_0 = 2^1200 (above f64::MAX), rescued in matvec by alpha = 2^-1000.
        let b3_data = [pow2(600)];
        let b3 = MatRef::from_col_major_slice(&b3_data, 1, 1).unwrap();
        let op3 = LowRankPlusDiag::with_scalar_diag(pow2(-1000), b3, 0.0).unwrap();
        assert_eq!(op3.matvec(&[pow2(600)]).unwrap()[0], pow2(800));

        // 4. Least subnormal u = 2^-1074 preserved without flushing.
        let u = f64::from_bits(1);
        let b_unit = MatRef::from_col_major_slice(&[1.0], 1, 1).unwrap();
        let op_sub = LowRankPlusDiag::with_scalar_diag(u, b_unit, 0.0).unwrap();
        assert_eq!(op_sub.quad_form(&[1.0]).unwrap().to_bits(), 1);
        assert_eq!(op_sub.matvec(&[1.0]).unwrap()[0].to_bits(), 1);

        // 5. Multi-row T = 70 > STACK_SCRATCH_LEN (64) at extreme scale (1e-200 and 1e200),
        //    including an ultra-wide exponent span across rows of B * v.
        let t_big = 70;
        let b_wide = Mat::from_fn(t_big, 2, |k, j| {
            if k == 0 && j == 0 {
                pow2(600)
            } else if k == t_big - 1 && j == 1 {
                pow2(-600)
            } else {
                0.0
            }
        });
        let d_wide = [0.0, pow2(601)];
        let op_wide = LowRankPlusDiag::with_diag(pow2(-600), b_wide.as_ref(), &d_wide).unwrap();
        let v_wide = [pow2(-300), pow2(-300)];
        let mut wide_ws = Workspace::with_capacity_bytes(op_wide.workspace_bytes()).unwrap();
        let wide_cap_before = wide_ws.capacity_bytes();
        // Row 0: (B v)_0 = 2^300 -> alpha * B[0,0] * t_0 = 2^-600 * 2^600 * 2^300 = 2^300.
        // Row 69: (B v)_69 = 2^-900 -> alpha * B[69,1] * t_69 = 2^-600 * 2^-600 * 2^-900 (negligible next to d_1 v_1 = 2^301).
        let mut out_wide = [0.0; 2];
        op_wide
            .matvec_into(&v_wide, &mut out_wide, &mut wide_ws)
            .unwrap();
        assert_eq!(wide_ws.capacity_bytes(), wide_cap_before);
        assert_eq!(out_wide, [pow2(300), pow2(301)]);
        assert_eq!(
            op_wide.matvec(&v_wide).unwrap().as_slice(),
            &[pow2(300), pow2(301)]
        );
        // quad_form: 2^-600 * (2^600 + 2^-1800) + 2^601 * 2^-600 = 1.0 + 2.0 = 3.0
        assert_eq!(
            op_wide
                .quad_form_with_workspace(&v_wide, &mut wide_ws)
                .unwrap(),
            3.0
        );
        assert_eq!(wide_ws.capacity_bytes(), wide_cap_before);
        assert_eq!(op_wide.quad_form(&v_wide).unwrap(), 3.0);

        // 6. Regression for T = 65 > STACK_SCRATCH_LEN (64) ultra-wide multi-row span (> 1023 binades,
        //    both `!safe_op` and `safe_op && !safe_v`) with pre-sized `op.workspace_bytes()` (zero growth).
        for (b_exp, v_exp, want_0, want_1) in [
            (300, 300, pow2(900), pow2(-900)),
            (100, 500, pow2(700), pow2(-700)),
        ] {
            let b65 = Mat::from_fn(65, 2, |k, j| {
                if k == 0 && j == 0 {
                    pow2(b_exp)
                } else if k == 1 && j == 1 {
                    pow2(-b_exp)
                } else {
                    0.0
                }
            });
            let op65 = LowRankPlusDiag::with_scalar_diag(1.0, b65.as_ref(), 0.0).unwrap();
            let mut ws65 = Workspace::with_capacity_bytes(op65.workspace_bytes()).unwrap();
            let cap65 = ws65.capacity_bytes();
            let mut out65 = [f64::NAN; 2];
            op65.matvec_into(&[pow2(v_exp), pow2(-v_exp)], &mut out65, &mut ws65)
                .unwrap();
            assert_eq!(ws65.capacity_bytes(), cap65);
            assert_eq!(out65, [want_0, want_1]);
            assert_eq!(
                op65.matvec(&[pow2(v_exp), pow2(-v_exp)])
                    .unwrap()
                    .as_slice(),
                &[want_0, want_1]
            );
        }
    }

    #[test]
    fn heavy_mixed_sign_cancellation_recovers_exact_unit_residual() {
        let mut ws = Workspace::new();

        // 1. Positive alpha * ||B v||^2 (1e20 + 1.0) cancelling negative sum d_i v_i^2 (-1e20) -> 1.0.
        let b1 = MatRef::from_row_major_slice(&[1e10, 0.0, 0.0, 1.0], 2, 2).unwrap();
        let op1 = LowRankPlusDiag::with_diag(1.0, b1, &[-1e20, 0.0]).unwrap();
        assert_eq!(op1.quad_form(&[1.0, 1.0]).unwrap(), 1.0);
        assert_eq!(
            op1.quad_form_with_workspace(&[1.0, 1.0], &mut ws).unwrap(),
            1.0
        );

        // 2. Negative alpha * ||B v||^2 (-1e20) cancelling positive sum d_i v_i^2 (1e20 + 1.0) -> 1.0.
        let b2 = MatRef::from_row_major_slice(&[1e10, 0.0], 1, 2).unwrap();
        let op2 = LowRankPlusDiag::with_diag(-1.0, b2, &[1e20, 1.0]).unwrap();
        assert_eq!(op2.quad_form(&[1.0, 1.0]).unwrap(), 1.0);

        // 3. Low bit of single row square: (2^30 + 1)^2 = 2^60 + 2^31 + 1 cancelling -(2^60 + 2^31) -> 1.0.
        let b3_data = [pow2(30), 1.0];
        let b3 = MatRef::from_row_major_slice(&b3_data, 1, 2).unwrap();
        let d3 = [-(pow2(60) + pow2(31)), 0.0];
        let op3 = LowRankPlusDiag::with_diag(1.0, b3, &d3).unwrap();
        assert_eq!(op3.quad_form(&[1.0, 1.0]).unwrap(), 1.0);

        // 4. Intra-row cancellation inside B * v when signed sum vanishes OR when diag != 0 / other rows
        //    keep outer `signed > 0` (Blocking Bug 1A regressions across row-major, col-major, and T > 64).
        let b4 = MatRef::from_row_major_slice(&[1e20, 1.0, -1e20], 1, 3).unwrap();
        let op4 = LowRankPlusDiag::with_scalar_diag(1.0, b4, 0.0).unwrap();
        assert_eq!(op4.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 1.0);

        let b4_diag_rm = Mat::from_row_major_slice(&[1e20, 1.0, -1e20], 1, 3).unwrap();
        let b4_diag_cm = b4_diag_rm.as_ref().to_owned_mat();
        for view in [b4_diag_rm.as_ref(), b4_diag_cm.as_ref()] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
            assert_eq!(op.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 4.0);
            assert_eq!(
                op.quad_form_with_workspace(&[1.0, 1.0, 1.0], &mut ws)
                    .unwrap(),
                4.0
            );
        }

        let row_80 = [pow2(80), 1.0e6, -pow2(80)];
        let b_80_rm = MatRef::from_row_major_slice(&row_80, 1, 3).unwrap();
        let b_80_cm2 = Mat::from_fn(2, 3, |k, j| if k == 0 { row_80[j] } else { 0.0 });
        let mut strided_80 = [0.0; 16];
        for (j, &val) in row_80.iter().enumerate() {
            strided_80[j * 5] = val;
        }
        let b_80_gen = MatRef::from_strided_slice(&strided_80, 2, 3, 2, 5).unwrap();
        for view in [b_80_rm, b_80_cm2.as_ref(), b_80_gen] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
            assert_eq!(op.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 1_000_000_000_003.0);
            assert_eq!(
                op.quad_form_with_workspace(&[1.0, 1.0, 1.0], &mut ws)
                    .unwrap(),
                1_000_000_000_003.0
            );
        }

        // Multi-row (including T = 66 > 64) where row 0 is well-conditioned and last row cancels.
        let t_multi = if cfg!(miri) { 5 } else { 66 };
        let b_multi_cm = Mat::from_fn(t_multi, 3, |k, j| {
            if k == 0 {
                [2.0, 0.0, 0.0][j]
            } else if k == t_multi - 1 {
                [1e20, 1.0e3, -1e20][j]
            } else {
                0.0
            }
        });
        let b_multi_rm = b_multi_cm.to_row_major();
        for view in [b_multi_cm.as_ref(), b_multi_rm.as_ref()] {
            let op = LowRankPlusDiag::with_scalar_diag(1.0, view, 1.0).unwrap();
            assert_eq!(op.quad_form(&[1.0, 1.0, 1.0]).unwrap(), 1_000_007.0);
        }

        // 5. Intra-diagonal same-lane cancellation across 4-way lanes: indices 0, 4, 8 cancel, leaving 1.0.
        let b5 = MatRef::from_col_major_slice(&[], 0, 9).unwrap();
        let mut d5 = [0.0; 9];
        d5[0] = 1e20;
        d5[4] = 1.0;
        d5[8] = -1e20;
        let op5 = LowRankPlusDiag::with_diag(0.0, b5, &d5).unwrap();
        assert_eq!(op5.quad_form(&[1.0; 9]).unwrap(), 1.0);

        // 6. Extreme-exponent cross-term beyond f64::MAX AND 600 bits wide:
        //    (2^600 + 1)^2 - (2^600)^2 - 2^601 = 2^1200 + 2^601 + 1 - 2^1200 - 2^601 == 1.0!
        let b6 = MatRef::from_row_major_slice(&[1.0, 1.0], 1, 2).unwrap();
        let d6 = [-1.0, -pow2(601)];
        let op6 = LowRankPlusDiag::with_diag(1.0, b6, &d6).unwrap();
        assert_eq!(op6.quad_form(&[pow2(600), 1.0]).unwrap(), 1.0);

        // 7. Cancelling overflow above f64::MAX in matvec recovers exact finite entries.
        let b7_data = [pow2(600), 0.0];
        let b7 = MatRef::from_row_major_slice(&b7_data, 1, 2).unwrap();
        let d7 = [-pow2(600), 3.0];
        let op7 = LowRankPlusDiag::with_diag(pow2(-600), b7, &d7).unwrap();
        let mut out7 = [99.0; 2];
        op7.matvec_into(&[pow2(600), 1.0], &mut out7, &mut ws)
            .unwrap();
        assert_eq!(out7, [0.0, 3.0]);
    }

    #[test]
    fn fail_closed_validation_and_overflow_errors_preserve_outputs() {
        let mut ws = Workspace::new();
        let clean_b = MatRef::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();

        // 1. Constructor dimension mismatch and oversized logical factor rejection.
        assert!(matches!(
            LowRankPlusDiag::with_diag(1.0, clean_b, &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        let huge_b = MatRef::from_strided_slice(&[1.0], usize::MAX, 2, 0, 0).unwrap();
        assert!(matches!(
            LowRankPlusDiag::with_scalar_diag(1.0, huge_b, 0.0),
            Err(Error::InvalidInput { .. })
        ));

        // 2. Constructor non-finite checks on alpha, diag, and B (canonical col-major offset).
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                LowRankPlusDiag::with_scalar_diag(bad, clean_b, 1.0),
                Err(Error::NonFiniteInput {
                    name: "alpha".into(),
                    index: 0,
                })
            );
            assert_eq!(
                LowRankPlusDiag::with_scalar_diag(1.0, clean_b, bad),
                Err(Error::NonFiniteInput {
                    name: "diag".into(),
                    index: 0,
                })
            );
            assert_eq!(
                LowRankPlusDiag::with_diag(1.0, clean_b, &[1.0, bad]),
                Err(Error::NonFiniteInput {
                    name: "diag".into(),
                    index: 1,
                })
            );
        }
        // Row-major [1.0, NaN; Inf, 4.0] has col-major entries [1.0, Inf, NaN, 4.0] -> earliest index 1.
        let bad_b_rm =
            MatRef::from_row_major_slice(&[1.0, f64::NAN, f64::INFINITY, 4.0], 2, 2).unwrap();
        assert_eq!(
            LowRankPlusDiag::with_scalar_diag(0.0, bad_b_rm, 1.0),
            Err(Error::NonFiniteInput {
                name: "b".into(),
                index: 1,
            })
        );

        // 3. Method dimension mismatch & non-finite v leave destination untouched.
        let op = LowRankPlusDiag::with_diag(1.0, clean_b, &[0.5, 1.5]).unwrap();
        let mut out = [99.0, -99.0];
        assert!(matches!(
            op.matvec_into(&[1.0], &mut out, &mut ws),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            op.matvec_into(&[1.0, 2.0], &mut out[..1], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            op.matvec(&[1.0, 2.0, 3.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            op.quad_form(&[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
        assert!(matches!(
            op.quad_form_with_workspace(&[1.0, 2.0, 3.0], &mut ws),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert_eq!(
            op.matvec_into(&[1.0, f64::NAN], &mut out, &mut ws),
            Err(Error::NonFiniteInput {
                name: "v".into(),
                index: 1,
            })
        );
        assert_eq!(
            op.quad_form(&[f64::NEG_INFINITY, 1.0]),
            Err(Error::NonFiniteInput {
                name: "v".into(),
                index: 0,
            })
        );
        assert_eq!(out, [99.0, -99.0]);

        // 4. Genuine overflow and nonzero underflow fail closed with NumericalInstability
        //    (never returning Ok(inf) or flushing a nonzero extreme result) and preserve `out`.
        let b_1 = MatRef::from_col_major_slice(&[1e200], 1, 1).unwrap();
        let op_ovf = LowRankPlusDiag::with_scalar_diag(1.0, b_1, 0.0).unwrap();
        let mut out1 = [77.0];
        assert!(matches!(
            op_ovf.quad_form(&[1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_ovf.matvec_into(&[1.0], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out1, [77.0]);

        let b_udf = MatRef::from_col_major_slice(&[1e-200], 1, 1).unwrap();
        let op_udf = LowRankPlusDiag::with_scalar_diag(1.0, b_udf, 0.0).unwrap();
        assert!(matches!(
            op_udf.quad_form(&[1.0]),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_udf.matvec_into(&[1.0], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out1, [77.0]);

        // Pure diagonal overflow & underflow when alpha = 0.0 also fail closed without mutating `out`.
        let op_diag_ovf = LowRankPlusDiag::with_scalar_diag(0.0, b_1, f64::MAX).unwrap();
        assert!(matches!(
            op_diag_ovf.matvec_into(&[2.0], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_diag_ovf.quad_form(&[2.0]),
            Err(Error::NumericalInstability { .. })
        ));
        let op_diag_udf = LowRankPlusDiag::with_scalar_diag(0.0, b_1, f64::from_bits(1)).unwrap();
        assert!(matches!(
            op_diag_udf.matvec_into(&[0.5], &mut out1, &mut ws),
            Err(Error::NumericalInstability { .. })
        ));
        assert!(matches!(
            op_diag_udf.quad_form(&[0.5]),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(out1, [77.0]);
    }
}
