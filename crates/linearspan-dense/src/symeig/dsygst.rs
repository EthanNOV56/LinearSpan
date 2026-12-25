//! Blocked right-looking symmetric-definite congruence reduction (`LAPACK dsygst` / `dsygs2`,
//! `ITYPE = 1`, `UPLO = 'L'`): overwrites the lower triangle of a symmetric matrix $A$ in place
//! with $\widehat{A} = L^{-1} A L^{-\top}$ given a lower-triangular Cholesky factor $L$, and
//! drives [`super::GenSymEig`] across both an ordinary-range zero-equilibration fast path and the
//! full dyadic-equilibrated extreme-scale solver.
//!
//! ## Block-factorization structure (`DSYGST_NB = 48`)
//!
//! Choosing panel width `48 = 2 * lcm(MR = 8, NR = 6)` (`16` under Miri) aligns every interior
//! right-side solve ($A_{21} L_{11}^{-\top}$), half-step symmetric panel multiply
//! ($\Delta_{21} = -\frac{1}{2} L_{21} \widehat{A}_{11}$), and left-side trailing triangular solve
//! ($L_{22}^{-1} A_{21}$) on exact multiples of both `MR = 8` and `NR = 6` with zero microkernel
//! column fringe. Caching $\Delta_{21}$ once in the idle output-eigenvector buffer before
//! [`SymEig`](super::SymEig) executes eliminates the duplicate panel `SYMM` forced on workspace-free
//! Fortran 77 `DSYGST`, cutting total congruence work from $2 n^3$ `TRSM` FLOPs down to
//! $\frac{1}{3} n^3$ `TRSM` FLOPs plus $\frac{2}{3} n^3$ AVX2 `SYR2K` FLOPs.
//!
//! ## Exact dyadic invariance on the ordinary-range fast path
//!
//! Whenever all nonzero entries of $A$ and $B$ lie in $[2^{-200}, 2^{200})$, $B_{ii} \in [2^{-60}, 2^{60}]$,
//! $\max_i B_{ii} / \min_i B_{ii} \le 2^{20}$, and $\min_i (L_B)_{ii} \ge 2^{-100}$, power-of-two
//! diagonal equilibration $D_B = \operatorname{diag}(2^{e_i})$ shifts only IEEE-754 exponents
//! without touching any 53-bit mantissa and cancels algebraically out of
//! $L_C^{-1} (D_B \operatorname{sym}(A) D_B) L_C^{-\top} = L_B^{-1} \operatorname{sym}(A) L_B^{-\top}$
//! with `a_shift = 0`. Factoring $\operatorname{sym}(B)$ in place and running `dsygst` directly
//! avoids all per-entry `ilog2` / `ldexp` loops, `SolveRange` growth scans, and extra $n \times n$
//! copies while falling back cleanly to exact dyadic equilibration on any extreme-scale or
//! near-singular input.

use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas3::syr2k_lower_into;
use linearspan_blas::{
    gemm_into, mirror_lower_to_upper_in_place, trsm_lower_left_in_place,
    trsm_lower_t_left_in_place, trsm_lower_t_right_in_place, trsm_upper_left_in_place,
    trsv_lower_in_place,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, validate_finite_mat_named,
    validate_finite_slice_named,
};

use super::sbr::panel_gemm_par;
use super::{
    GenSymEig, SYMEIG_DC_THRESHOLD, SymEig, SymEigBuffer, copy_lower_strided, resolve_symeig_par,
    symmetric_avg, symmetric_parts,
};
use crate::{
    Cholesky, CholeskyJitterPolicy, EquilibratedCholesky, ilog2_floor_pos, pow2_f64,
    scale_by_pow2_exp,
};

/// Panel block width `48 = 2 * lcm(MR = 8, NR = 6)` (`16` under Miri).
#[cfg(not(miri))]
pub(super) const DSYGST_NB: usize = 48;
#[cfg(miri)]
pub(super) const DSYGST_NB: usize = 16;

/// Magnitude bit bounds `[2^-200, 2^200)` for the ordinary-range `GenSymEig` fast path.
const ORD_LO_BITS: u64 = ((1023 - 200) as u64) << 52;
const ORD_HI_BITS: u64 = ((1023 + 200) as u64) << 52;

/// Magnitude bit bounds `[2^-280, 2^280)` matching `linearspan_blas::products::ordinary` so
/// checked `gemm_into` takes its direct SIMD path without triggering `exact_gemm` on subnormals.
const BLAS_ORD_LO_BITS: u64 = ((1023 - 280) as u64) << 52;
const BLAS_ORD_HI_BITS: u64 = ((1023 + 280) as u64) << 52;

/// Magnitude bit bounds `[2^-500, 2^500)` where `1.0 / l_kk` and `(a_kk * inv) * inv` stay well
/// inside normal IEEE-754 range without subnormal or overflow distortion.
const RECIP_SAFE_LO_BITS: u64 = ((1023 - 500) as u64) << 52;
const RECIP_SAFE_HI_BITS: u64 = ((1023 + 500) as u64) << 52;

#[inline(always)]
fn is_in_exp_window(v: f64, lo_bits: u64, hi_bits: u64) -> bool {
    let bits = v.to_bits() & (u64::MAX >> 1);
    (bits == 0) | (bits.wrapping_sub(lo_bits) < hi_bits - lo_bits)
}

#[inline]
fn slice_in_exp_window(slice: &[f64], lo_bits: u64, hi_bits: u64) -> bool {
    let span = hi_bits - lo_bits;
    let mask = u64::MAX >> 1;
    let (chunks, tail) = slice.as_chunks::<8>();
    let mut bad = [0_u64; 8];
    for chunk in chunks {
        for i in 0..8 {
            let bits = chunk[i].to_bits() & mask;
            bad[i] |= u64::from((bits != 0) & (bits.wrapping_sub(lo_bits) >= span));
        }
    }
    if (bad[0] | bad[1] | bad[2] | bad[3] | bad[4] | bad[5] | bad[6] | bad[7]) != 0 {
        return false;
    }
    tail.iter().all(|&v| is_in_exp_window(v, lo_bits, hi_bits))
}

#[cold]
fn congruence_instability() -> Error {
    Error::NumericalInstability {
        detail: "GenSymEig congruence produced non-finite values".to_owned(),
    }
}

#[cold]
fn col_major_required() -> Error {
    Error::InvalidInput {
        detail: "dsygst_lower_in_place requires column-major scratch matrices".to_owned(),
    }
}

#[inline]
fn map_blas_congruence_err(err: Error) -> Error {
    match err {
        Error::AllocationFailed { .. } => err,
        _ => congruence_instability(),
    }
}

/// Validate finiteness of `a` (reporting canonical column-major `Error::NonFiniteInput { name, index }`),
/// returning `Ok(true)` when every entry of `a` is `0.0` or has magnitude in `[2^-200, 2^200)`.
pub(super) fn check_ordinary_or_validate_finite(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    let (nrows, ncols) = a.shape();
    nrows
        .checked_mul(ncols)
        .ok_or_else(|| Error::InvalidInput {
            detail: "matrix element count overflows usize".to_owned(),
        })?;
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        if slice_in_exp_window(flat, ORD_LO_BITS, ORD_HI_BITS) {
            return Ok(true);
        }
        validate_finite_mat_named(name, a)?;
        return Ok(false);
    }
    validate_finite_mat_named(name, a)?;
    if let Some((data, cs)) = a.try_strided_col_major() {
        return Ok((0..ncols).all(|j| {
            slice_in_exp_window(&data[j * cs..j * cs + nrows], ORD_LO_BITS, ORD_HI_BITS)
        }));
    }
    if let Some((data, rs)) = a.try_strided_row_major() {
        return Ok((0..nrows).all(|i| {
            slice_in_exp_window(&data[i * rs..i * rs + ncols], ORD_LO_BITS, ORD_HI_BITS)
        }));
    }
    let mut ord = true;
    for j in 0..ncols {
        for i in 0..nrows {
            ord &= is_in_exp_window(a[(i, j)], ORD_LO_BITS, ORD_HI_BITS);
        }
    }
    Ok(ord)
}

/// Fast 4-column unrolled forward substitution `u <- L22^{-1} u` using precomputed normal-range
/// pivot reciprocals `inv_diag` (`0` divisions, `0` redundant pivot scans).
#[inline(always)]
fn trsv_lower_recip(l_data: &[f64], l_ld: usize, inv_diag: &[f64], u: &mut [f64]) {
    let n = u.len();
    let mut i = 0_usize;
    while i + 4 <= n {
        let cols: [&[f64]; 4] = core::array::from_fn(|p| &l_data[(i + p) * l_ld..][..n]);
        let mut coeff = [0.0_f64; 4];
        for p in 0..4 {
            let j = i + p;
            let mut v = u[j];
            for q in 0..p {
                v = coeff[q].mul_add(cols[q][j], v);
            }
            v *= inv_diag[j];
            u[j] = v;
            coeff[p] = -v;
        }
        let rem_range = (i + 4)..n;
        let [c0, c1, c2, c3] = cols.map(|col| &col[rem_range.clone()]);
        for (r, y) in u[rem_range].iter_mut().enumerate() {
            let v = coeff[0].mul_add(c0[r], *y);
            let v = coeff[1].mul_add(c1[r], v);
            let v = coeff[2].mul_add(c2[r], v);
            *y = coeff[3].mul_add(c3[r], v);
        }
        i += 4;
    }
    for j in i..n {
        let col = &l_data[j * l_ld..][..n];
        let v = u[j] * inv_diag[j];
        u[j] = v;
        let neg_v = -v;
        if neg_v != 0.0 {
            for r in (j + 1)..n {
                u[r] = neg_v.mul_add(col[r], u[r]);
            }
        }
    }
}

/// Unblocked lower-triangle symmetric-definite congruence (`LAPACK dsygs2`, `ITYPE = 1`,
/// `UPLO = 'L'`): overwrites the lower triangle ($i \ge j$) of column-major `a` with
/// $L^{-1} A L^{-\top}$ while leaving strict upper triangles ($i < j$) of `a` and `l` unread and
/// untouched.
pub(super) fn dsygs2_lower(mut a: MatMut<'_, f64>, l: MatRef<'_, f64>) -> Result<()> {
    let m = a.nrows();
    if a.ncols() != m || l.shape() != (m, m) {
        return Err(Error::DimensionMismatch {
            context: "dsygs2_lower square block shape".to_owned(),
            expected: m,
            actual: l.nrows(),
        });
    }

    let mut inv_buf = [0.0_f64; DSYGST_NB];
    let fast_recip = if m <= DSYGST_NB
        && let Some((l_data, l_ld)) = l.try_strided_col_major()
    {
        let mut all_safe = true;
        for (k, slot) in inv_buf[..m].iter_mut().enumerate() {
            let l_kk = l_data[k * l_ld + k];
            if !l_kk.is_finite() || l_kk <= 0.0 {
                return Err(congruence_instability());
            }
            let bits = l_kk.to_bits();
            if bits.wrapping_sub(RECIP_SAFE_LO_BITS) < RECIP_SAFE_HI_BITS - RECIP_SAFE_LO_BITS {
                *slot = 1.0 / l_kk;
            } else {
                all_safe = false;
                break;
            }
        }
        all_safe.then_some((l_data, l_ld))
    } else {
        None
    };

    for k in 0..m {
        let l_kk = l[(k, k)];
        if !l_kk.is_finite() || l_kk <= 0.0 {
            return Err(congruence_instability());
        }
        let ak = if fast_recip.is_some() {
            let inv = inv_buf[k];
            (a[(k, k)] * inv) * inv
        } else {
            (a[(k, k)] / l_kk) / l_kk
        };
        if !ak.is_finite() {
            return Err(congruence_instability());
        }
        a[(k, k)] = ak;
        let tail = m - k - 1;
        if tail == 0 {
            continue;
        }
        let ct = -0.5 * ak;

        let sub = a.reborrow_mut().submatrix_mut(k + 1, k, tail, tail + 1)?;
        let (mut a21_col_mat, mut a22) = sub.split_at_col_mut(1)?;
        let u = a21_col_mat
            .col_slice_mut(0, 0, tail)
            .ok_or_else(col_major_required)?;
        let l_col_view = l.col(k)?;
        let l_col_full = l_col_view
            .try_as_col_major_slice()
            .ok_or_else(col_major_required)?;
        let l21 = &l_col_full[k + 1..m];

        if let Some((l_data, l_ld)) = fast_recip {
            let inv_lkk = inv_buf[k];
            let l22_offset = (k + 1) * l_ld + (k + 1);
            let l22_data = &l_data[l22_offset..];
            let inv_tail = &inv_buf[k + 1..m];
            let ok = with_fma(
                #[inline(always)]
                || -> Result<bool> {
                    for (u_val, &l_val) in u.iter_mut().zip(l21) {
                        *u_val = ct.mul_add(l_val, *u_val * inv_lkk);
                    }
                    for c in 0..tail {
                        let uc = u[c];
                        let lc = l21[c];
                        if uc == 0.0 && lc == 0.0 {
                            continue;
                        }
                        let neg_uc = -uc;
                        let neg_lc = -lc;
                        let dst = a22
                            .col_slice_mut(c, c, tail - c)
                            .ok_or_else(col_major_required)?;
                        for ((val, &ur), &lr) in dst.iter_mut().zip(&u[c..]).zip(&l21[c..]) {
                            *val = neg_uc.mul_add(lr, neg_lc.mul_add(ur, *val));
                        }
                    }
                    for (u_val, &l_val) in u.iter_mut().zip(l21) {
                        *u_val = ct.mul_add(l_val, *u_val);
                    }
                    trsv_lower_recip(l22_data, l_ld, inv_tail, u);
                    Ok(u.iter().fold(true, |acc, x| acc & x.is_finite()))
                },
            )?;
            if !ok {
                return Err(congruence_instability());
            }
            continue;
        }

        // Steps 2–4 (extreme-scale exact division fallback): u <- a[k+1:, k] / l_kk + ct * l[k+1:, k]
        let finite_u1 = with_fma(
            #[inline(always)]
            || {
                let mut ok = true;
                for (u_val, &l_val) in u.iter_mut().zip(l21) {
                    let next = ct.mul_add(l_val, *u_val / l_kk);
                    ok &= next.is_finite();
                    *u_val = next;
                }
                ok
            },
        );
        if !finite_u1 {
            return Err(congruence_instability());
        }

        // Step 5: lower-triangle rank-2 update A22 <- A22 - u * l21^T - l21 * u^T
        with_fma(
            #[inline(always)]
            || -> Result<()> {
                for c in 0..tail {
                    let uc = u[c];
                    let lc = l21[c];
                    if uc == 0.0 && lc == 0.0 {
                        continue;
                    }
                    let neg_uc = -uc;
                    let neg_lc = -lc;
                    let dst = a22
                        .col_slice_mut(c, c, tail - c)
                        .ok_or_else(col_major_required)?;
                    for ((val, &ur), &lr) in dst.iter_mut().zip(&u[c..]).zip(&l21[c..]) {
                        *val = neg_uc.mul_add(lr, neg_lc.mul_add(ur, *val));
                    }
                }
                Ok(())
            },
        )?;

        // Step 6: u <- u + ct * l21
        let finite_u2 = with_fma(
            #[inline(always)]
            || {
                let mut ok = true;
                for (u_val, &l_val) in u.iter_mut().zip(l21) {
                    let next = ct.mul_add(l_val, *u_val);
                    ok &= next.is_finite();
                    *u_val = next;
                }
                ok
            },
        );
        if !finite_u2 {
            return Err(congruence_instability());
        }

        // Step 7: u <- L22^{-1} u
        let l22 = l.submatrix(k + 1, k + 1, tail, tail)?;
        trsv_lower_in_place(l22, u).map_err(map_blas_congruence_err)?;
        if !u.iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err(congruence_instability());
        }
    }
    Ok(())
}

#[cold]
fn compute_half_symm_fallback(
    mut delta21: MatMut<'_, f64>,
    l21: MatRef<'_, f64>,
    a11_sym: MatRef<'_, f64>,
) -> Result<()> {
    let (rem, kb) = delta21.shape();
    delta21.fill(0.0);
    with_fma(|| -> Result<()> {
        for col in 0..kb {
            let dst = delta21
                .col_slice_mut(0, col, rem)
                .ok_or_else(col_major_required)?;
            for p in 0..kb {
                let coeff = -0.5 * a11_sym[(p, col)];
                if coeff == 0.0 {
                    continue;
                }
                let l_col_view = l21.col(p)?;
                let l_col = l_col_view
                    .try_as_col_major_slice()
                    .ok_or_else(col_major_required)?;
                for (d, &lv) in dst.iter_mut().zip(l_col) {
                    *d = coeff.mul_add(lv, *d);
                }
            }
            if !dst.iter().fold(true, |ok, x| ok & x.is_finite()) {
                return Err(congruence_instability());
            }
        }
        Ok(())
    })
}

/// Compute `delta21 = -0.5 * l21 * a11_sym`, dispatching ordinary-range panels to BLIS `gemm_into`
/// and subnormal/extreme-scale panels to IEEE-754 FMA accumulation so subnormal cross-terms can
/// flush naturally to zero before adding onto `a21`.
fn compute_half_symm(
    delta21: MatMut<'_, f64>,
    l21: MatRef<'_, f64>,
    a11_sym_slice: &[f64],
    a11_sym: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let ord_a11 = a11_sym_slice.iter().fold(true, |ok, &v| {
        ok & is_in_exp_window(v, BLAS_ORD_LO_BITS, BLAS_ORD_HI_BITS)
    });
    let ord_l21 = if ord_a11 && let Some((data, cs)) = l21.try_strided_col_major() {
        let rows = l21.nrows();
        (0..l21.ncols()).all(|j| {
            data[j * cs..j * cs + rows].iter().fold(true, |ok, &v| {
                ok & is_in_exp_window(v, BLAS_ORD_LO_BITS, BLAS_ORD_HI_BITS)
            })
        })
    } else {
        false
    };
    if ord_a11 && ord_l21 {
        gemm_into(0.0, delta21, -0.5, l21, a11_sym, par, ws).map_err(map_blas_congruence_err)
    } else {
        compute_half_symm_fallback(delta21, l21, a11_sym)
    }
}

#[inline]
fn add_panel_in_place(a21: &mut MatMut<'_, f64>, delta21: MatRef<'_, f64>) -> Result<()> {
    let (rem, kb) = a21.shape();
    for col in 0..kb {
        let dst = a21
            .col_slice_mut(0, col, rem)
            .ok_or_else(col_major_required)?;
        let src_view = delta21.col(col)?;
        let src = src_view
            .try_as_col_major_slice()
            .ok_or_else(col_major_required)?;
        let mut ok = true;
        for (d, &s) in dst.iter_mut().zip(src) {
            let next = *d + s;
            ok &= next.is_finite();
            *d = next;
        }
        if !ok {
            return Err(congruence_instability());
        }
    }
    Ok(())
}

/// Blocked lower-triangle symmetric-definite congruence (`LAPACK dsygst`, `ITYPE = 1`,
/// `UPLO = 'L'`): overwrites the lower triangle ($i \ge j$) of column-major $n \times n$ matrix
/// `a` with $L^{-1} A L^{-\top}$ while leaving strict upper triangles ($i < j$) of `a` and `l`
/// unread and untouched.
///
/// `panel_scratch` must be a column-major matrix with at least `(n - DSYGST_NB)` rows and
/// `DSYGST_NB` columns when `n > DSYGST_NB` (callers lend the idle `n x n` output eigenvector
/// matrix before [`SymEig`](super::SymEig) populates it, requiring `0` additional heap allocations).
pub(super) fn dsygst_lower_in_place(
    mut a: MatMut<'_, f64>,
    l: MatRef<'_, f64>,
    mut panel_scratch: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n || l.shape() != (n, n) {
        return Err(Error::DimensionMismatch {
            context: "dsygst_lower_in_place square matrix shape".to_owned(),
            expected: n,
            actual: l.nrows(),
        });
    }
    if n <= DSYGST_NB {
        return dsygs2_lower(a, l);
    }
    if panel_scratch.nrows() < n - DSYGST_NB || panel_scratch.ncols() < DSYGST_NB {
        return Err(Error::DimensionMismatch {
            context: "dsygst_lower_in_place panel_scratch shape".to_owned(),
            expected: n - DSYGST_NB,
            actual: panel_scratch.nrows(),
        });
    }

    let mut a11_sym_buf = [0.0_f64; DSYGST_NB * DSYGST_NB];
    let mut k = 0_usize;
    while k < n {
        let kb = (n - k).min(DSYGST_NB);
        let rem = n - k - kb;
        if rem == 0 {
            dsygs2_lower(
                a.reborrow_mut().submatrix_mut(k, k, kb, kb)?,
                l.submatrix(k, k, kb, kb)?,
            )?;
            break;
        }

        let sub_a = a.reborrow_mut().submatrix_mut(k, k, kb + rem, kb + rem)?;
        let (mut a_left, a_right) = sub_a.split_at_col_mut(kb)?;
        let mut a22 = a_right.subrows_mut(kb, rem)?;

        let l11 = l.submatrix(k, k, kb, kb)?;
        let l21 = l.submatrix(k + kb, k, rem, kb)?;
        let l22 = l.submatrix(k + kb, k + kb, rem, rem)?;

        // 1. Unblocked congruence on diagonal block: A11 <- L11^{-1} A11 L11^{-T}.
        dsygs2_lower(a_left.reborrow_mut().subrows_mut(0, kb)?, l11)?;

        // Stage symmetric A11 tile on stack before mutably borrowing A21 below A11.
        let a11_slice = &mut a11_sym_buf[..kb * kb];
        {
            let a11_ref = a_left.as_ref().subrows(0, kb)?;
            for c in 0..kb {
                a11_slice[c * kb + c] = a11_ref[(c, c)];
                for r in (c + 1)..kb {
                    let v = a11_ref[(r, c)];
                    a11_slice[c * kb + r] = v;
                    a11_slice[r * kb + c] = v;
                }
            }
        }
        let mut a21 = a_left.subrows_mut(kb, rem)?;

        // 2. Right transposed triangular solve: A21 <- A21 L11^{-T}.
        let panel_par = panel_gemm_par(rem, kb, kb, par);
        trsm_lower_t_right_in_place(l11, a21.reborrow_mut(), panel_par, ws)
            .map_err(map_blas_congruence_err)?;

        // 3. Compute Delta21 = -0.5 * L21 * A11 once and apply first half-update A21 <- A21 + Delta21.
        let a11_sym = MatRef::from_col_major_slice(a11_slice, kb, kb)?;
        let mut delta21 = panel_scratch.reborrow_mut().submatrix_mut(0, 0, rem, kb)?;
        compute_half_symm(
            delta21.reborrow_mut(),
            l21,
            a11_slice,
            a11_sym,
            panel_par,
            ws,
        )?;
        add_panel_in_place(&mut a21, delta21.as_ref())?;

        // 4. Symmetric rank-2k update on lower triangle: A22 <- A22 - A21 L21^T - L21 A21^T.
        syr2k_lower_into(
            1.0,
            a22.reborrow_mut(),
            -1.0,
            a21.as_ref(),
            l21,
            panel_gemm_par(rem, rem, 2 * kb, par),
            ws,
        )
        .map_err(map_blas_congruence_err)?;

        // 5. Second half-update reusing cached Delta21: A21 <- A21 + Delta21.
        add_panel_in_place(&mut a21, delta21.as_ref())?;

        // 6. Left lower triangular solve: A21 <- L22^{-1} A21.
        trsm_lower_left_in_place(
            l22,
            a21.reborrow_mut(),
            panel_gemm_par(rem, kb, rem, par),
            ws,
        )
        .map_err(map_blas_congruence_err)?;
        for col in 0..kb {
            let col_slice = a21
                .col_slice_mut(0, col, rem)
                .ok_or_else(col_major_required)?;
            if !col_slice.iter().fold(true, |ok, x| ok & x.is_finite()) {
                return Err(congruence_instability());
            }
        }

        k += kb;
    }
    Ok(())
}

fn copy_symmetrized_lower_slice(
    src: MatRef<'_, f64>,
    dst_slice: &mut [f64],
    par: Par,
) -> Result<()> {
    let n = src.nrows();
    if let Some((input, ld)) = src.try_strided_col_major() {
        copy_lower_strided::<false>(input, ld, dst_slice, n, par)
    } else if let Some((input, ld)) = src.try_strided_row_major() {
        copy_lower_strided::<true>(input, ld, dst_slice, n, par)
    } else {
        for j in 0..n {
            dst_slice[j * n + j] = src[(j, j)];
            for i in (j + 1)..n {
                dst_slice[j * n + i] = symmetric_avg(src[(i, j)], src[(j, i)]);
            }
        }
        Ok(())
    }
}

fn ordinary_b_diagonal(b: MatRef<'_, f64>) -> Result<bool> {
    let n = b.nrows();
    let lo_bound = pow2_f64(-60);
    let hi_bound = pow2_f64(60);
    let spread_cap = pow2_f64(20);
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;
    for i in 0..n {
        let d = b[(i, i)];
        if d <= 0.0 {
            return Err(Error::NotPositiveDefinite {
                pivot_index: i,
                pivot_value: d,
            });
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    Ok(min_d >= lo_bound && max_d <= hi_bound && max_d <= min_d * spread_cap)
}

fn scan_lower_work(work_slice: &[f64], n: usize) -> Option<(f64, f64, bool, bool)> {
    let mut ok = true;
    let mut min_nz = f64::INFINITY;
    let mut max_abs = 0.0_f64;
    let mut diag_only = true;
    let mut tridiag = true;
    for j in 0..n {
        let col = &work_slice[j * n + j..(j + 1) * n];
        let d = col[0];
        ok &= d.is_finite();
        let dm = d.abs();
        if (dm != 0.0) & (dm < min_nz) {
            min_nz = dm;
        }
        if dm > max_abs {
            max_abs = dm;
        }
        if let Some(&sub) = col.get(1) {
            ok &= sub.is_finite();
            let sm = sub.abs();
            if sm != 0.0 {
                diag_only = false;
                if sm < min_nz {
                    min_nz = sm;
                }
                if sm > max_abs {
                    max_abs = sm;
                }
            }
        }
        if col.len() > 2 {
            let mut tail_nz = false;
            for &v in &col[2..] {
                ok &= v.is_finite();
                let mag = v.abs();
                if mag != 0.0 {
                    tail_nz = true;
                    if mag < min_nz {
                        min_nz = mag;
                    }
                    if mag > max_abs {
                        max_abs = mag;
                    }
                }
            }
            if tail_nz {
                diag_only = false;
                tridiag = false;
            }
        }
    }
    ok.then_some((min_nz, max_abs, diag_only, tridiag))
}

fn ordinary_workspace_bytes(n: usize, par: Par) -> Result<usize> {
    let k = 64_usize.min(n);
    let mut needed = linearspan_blas::blas3::gemm_workspace_bytes(n, n, k, par)?
        .max(linearspan_blas::block_householder_workspace_bytes(
            n.saturating_sub(1),
            32_usize.min(n.saturating_sub(2)).max(1),
            n,
            par,
        )?)
        .max(Workspace::bytes_for::<f64>(n.checked_mul(k + 3).ok_or(
            Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            },
        )?)?);
    if n >= SYMEIG_DC_THRESHOLD {
        needed = needed.max(crate::spectral::merge_bytes(n, n, 1, par)?);
        if n >= super::sbr::SYMEIG_SBR_FULL_THRESHOLD {
            needed = needed
                .max(super::sbr::sy2sb_frame_bytes(
                    n,
                    super::sbr::SBR_B_LARGE,
                    par,
                )?)
                .max(super::sbr::wy2_wy1_workspace_bytes(
                    n,
                    super::sbr::SBR_B_LARGE,
                    par,
                )?);
        }
    }
    Ok(needed)
}

fn stash_lower_as_strict_upper_and_diag(
    l_slice: &[f64],
    work_slice: &mut [f64],
    l_diag: &mut [f64],
    n: usize,
) {
    const STRIPE: usize = 32;
    for i in 0..n {
        l_diag[i] = l_slice[i * n + i];
    }
    for c0 in (0..n).step_by(STRIPE) {
        let c_end = (c0 + STRIPE).min(n);
        for r0 in (0..c_end).step_by(STRIPE) {
            let r_end = (r0 + STRIPE).min(c_end);
            for j in c0..c_end {
                let r_lim = r_end.min(j);
                let work_col = &mut work_slice[j * n..j * n + r_lim];
                for (i, dst) in work_col.iter_mut().enumerate().skip(r0) {
                    *dst = l_slice[i * n + j];
                }
            }
        }
    }
}

fn reduce_ordinary(a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: Par) -> Result<Option<GenSymEig>> {
    use crate::reuse::{resize, resize_mat};

    let n = a.nrows();
    let resolved = resolve_symeig_par(n, par);
    let run = |policy: Par| -> Result<Option<GenSymEig>> {
        let mut out = SymEigBuffer::new();
        let mut ws = Workspace::new();

        // Allocate only TWO `n x n` matrices (`out.output.eigenvectors` and `out.work`, matching
        // `SymEig::factor`): `eigenvectors` temporarily hosts `L_B` during `dsygst`, after which
        // `U_B = L_B^T` is stashed in the untouched strict upper triangle of `out.work` plus
        // `out.off_diag[n..2*n]` across `SymEig::solve_unscaled_work`.
        resize_mat(&mut out.output.eigenvectors, n, n)?;
        resize(&mut out.output.eigenvalues, n, 0.0)?;
        resize_mat(&mut out.work, n, n)?;
        resize(&mut out.off_diag, 2 * n, 0.0)?;
        resize(&mut out.taus, n.saturating_sub(2), 0.0)?;
        ws.preallocate(ordinary_workspace_bytes(n, policy)?)?;

        {
            let l_slice = out
                .output
                .eigenvectors
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_required)?;
            copy_symmetrized_lower_slice(b, l_slice, policy)?;
        }
        Cholesky::factor_in_place(
            out.output.eigenvectors.as_mut(),
            panel_gemm_par(n, n, n / 3, policy),
            &mut ws,
        )?;

        // Guard against severe interior pivot collapse so pathologically near-singular B
        // delegates to full equilibrated range/growth handling.
        let min_safe_pivot = pow2_f64(-100);
        if (0..n).any(|i| out.output.eigenvectors[(i, i)] < min_safe_pivot) {
            return Ok(None);
        }

        {
            let work_slice = out
                .work
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_required)?;
            copy_symmetrized_lower_slice(a, work_slice, policy)?;
        }
        if n <= DSYGST_NB {
            dsygs2_lower(out.work.as_mut(), out.output.eigenvectors.as_ref())?;
        } else {
            let mut panel_scratch = Mat::<f64>::try_zeros(n - DSYGST_NB, DSYGST_NB)?;
            dsygst_lower_in_place(
                out.work.as_mut(),
                out.output.eigenvectors.as_ref(),
                panel_scratch.as_mut(),
                policy,
                &mut ws,
            )?;
        }

        let Some((min_nz, max_abs, diag_only, tridiag)) = ({
            let work_slice = out
                .work
                .try_as_col_major_slice()
                .ok_or_else(col_major_required)?;
            scan_lower_work(work_slice, n)
        }) else {
            return Err(congruence_instability());
        };

        if !diag_only {
            let min_exp = ilog2_floor_pos(min_nz);
            let max_exp = ilog2_floor_pos(max_abs);
            let cert_free = !tridiag
                || i64::from(max_exp + 3) - (n as i64) * i64::from(max_exp - min_exp + 55) > -1075;
            if !cert_free || !(-250..=250).contains(&min_exp) || !(-250..=250).contains(&max_exp) {
                return Ok(None);
            }
        }

        {
            let l_slice = out
                .output
                .eigenvectors
                .try_as_col_major_slice()
                .ok_or_else(col_major_required)?;
            let work_slice = out
                .work
                .try_as_col_major_slice_mut()
                .ok_or_else(col_major_required)?;
            stash_lower_as_strict_upper_and_diag(
                l_slice,
                work_slice,
                &mut out.off_diag[n..2 * n],
                n,
            );
        }

        if diag_only {
            out.output.eigenvectors.as_mut().fill(0.0);
            for i in 0..n {
                let d_ii = out.work[(i, i)];
                out.output.eigenvalues[i] = if d_ii == 0.0 { 0.0 } else { d_ii };
                out.output.eigenvectors[(i, i)] = 1.0;
            }
            super::qr_iter::sort_eigenpairs_in_place(
                &mut out.output.eigenvalues,
                out.output.eigenvectors.as_mut(),
            )?;
        } else {
            SymEig::solve_unscaled_work(&mut out, policy, &mut ws)?;
        }

        for i in 0..n {
            out.work[(i, i)] = out.off_diag[n + i];
        }
        trsm_upper_left_in_place(
            out.work.as_ref(),
            out.output.eigenvectors.as_mut(),
            panel_gemm_par(n, n, n / 2, policy),
            &mut ws,
        )
        .map_err(map_blas_congruence_err)?;

        let SymEigBuffer {
            output:
                SymEig {
                    eigenvalues,
                    eigenvectors: v,
                },
            work,
            off_diag,
            taus,
            merge,
            wy,
            sbr,
        } = out;
        drop((ws, work, off_diag, taus, merge, wy, sbr));

        let v_slice = v.try_as_col_major_slice().ok_or_else(col_major_required)?;
        validate_finite_slice_named("v", v_slice).map_err(|_| Error::NumericalInstability {
            detail: "GenSymEig::factor generalized eigenvector overflowed finite f64 range"
                .to_owned(),
        })?;
        for (col, col_data) in v_slice.chunks_exact(n).enumerate() {
            if col_data.iter().all(|&x| x == 0.0) {
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "GenSymEig::factor generalized eigenvector {col} underflowed to zero"
                    ),
                });
            }
        }

        Ok(Some(GenSymEig {
            eigenvalues,
            eigenvectors: v,
        }))
    };

    if resolved.partition_budget() > 1 && n >= SYMEIG_DC_THRESHOLD {
        resolved.with_batch(|batch| batch.run(run))
    } else {
        run(resolved)
    }
}

fn reduce_equilibrated(a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: Par) -> Result<GenSymEig> {
    let n = a.nrows();
    let resolved = resolve_symeig_par(n, par);
    let eq_chol_b = EquilibratedCholesky::factor_validated(
        b,
        resolved,
        CholeskyJitterPolicy::Strict,
        |i, j| symmetric_parts(b[(i, j)], b[(j, i)]),
    )?;
    let diag_exps = eq_chol_b.diag_exponents();
    let l = eq_chol_b.equilibrated_factor().lower_factor();

    // Work in units of D sym(A) D. The exponents lie in [-2097, 2097].
    let entry = |i, j| {
        let (value, adjust) = symmetric_parts(a[(i, j)], a[(j, i)]);
        (value, diag_exps[i] + diag_exps[j] + adjust)
    };
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for j in 0..n {
        for i in j..n {
            let (value, shift) = entry(i, j);
            if value != 0.0 {
                let e = ilog2_floor_pos(value) + shift;
                lo = lo.min(e);
                hi = hi.max(e);
            }
        }
    }
    let a_shift = if lo > hi {
        0
    } else {
        // Reserve 48 bits for the triangular solves when possible.
        // For wider inputs, trade headroom for a lossless shift.
        let shift = crate::centered_spectrum_shift(lo, hi).min(975 - hi);
        shift.max(-1022 - lo).min(1023 - hi)
    };

    let mut a_tilde = Mat::<f64>::try_zeros(n, n)?;
    for j in 0..n {
        for i in j..n {
            let (value, shift) = entry(i, j);
            let shift = shift + a_shift;
            let scaled = scale_by_pow2_exp(value, shift);
            if crate::equilibration::scaling_lost_bits(value, scaled, shift) {
                return Err(Error::NumericalInstability {
                    detail: "GenSymEig congruence would discard input bits".to_owned(),
                });
            }
            a_tilde[(i, j)] = scaled;
        }
    }

    let mut ws = Workspace::new();
    let mut eig_buf = SymEigBuffer::new();
    crate::reuse::resize_mat(&mut eig_buf.output.eigenvectors, n, n)?;
    let mut run_congruence_and_evd = |policy: Par| -> Result<()> {
        dsygst_lower_in_place(
            a_tilde.as_mut(),
            l,
            eig_buf.output.eigenvectors.as_mut(),
            policy,
            &mut ws,
        )?;
        mirror_lower_to_upper_in_place(a_tilde.as_mut()).map_err(|_| congruence_instability())?;
        SymEig::compute(a_tilde.as_ref(), policy, &mut eig_buf, &mut ws, false)
    };
    if resolved.partition_budget() > 1 && n >= SYMEIG_DC_THRESHOLD {
        resolved.with_batch(|batch| batch.run(&mut run_congruence_and_evd))?;
    } else {
        run_congruence_and_evd(resolved)?;
    }
    drop(a_tilde);

    let SymEig {
        mut eigenvalues,
        eigenvectors: mut v,
    } = eig_buf.output;

    let mut lost_mode = false;
    for lam_m in &mut eigenvalues {
        let lam = scale_by_pow2_exp(*lam_m, -a_shift);
        if !lam.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "GenSymEig::factor generalized eigenvalue overflowed finite f64 range"
                    .to_owned(),
            });
        }
        let clean = if lam == 0.0 { 0.0 } else { lam };
        lost_mode |= *lam_m != 0.0 && clean == 0.0;
        *lam_m = clean;
    }
    if lost_mode {
        // Invertible congruence preserves the exact rank of sym(A).
        // Use the original data, before rounding in the congruence reduction.
        crate::spectral_rank::check_unscaled_spectrum(a, true, &eigenvalues, &mut ws)?;
    }

    // Back-transform B-orthonormal eigenvectors: V = D_B * L_C^{-\top} * U.
    trsm_lower_t_left_in_place(l, v.as_mut(), resolved, &mut ws)
        .map_err(map_blas_congruence_err)?;
    for col in 0..n {
        let mut any_nonzero = false;
        for (row, &ei) in diag_exps.iter().enumerate() {
            let val = scale_by_pow2_exp(v[(row, col)], ei);
            if !val.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: "GenSymEig::factor generalized eigenvector overflowed finite f64 range"
                        .to_owned(),
                });
            }
            if val != 0.0 {
                any_nonzero = true;
            }
            v[(row, col)] = val;
        }
        if !any_nonzero {
            return Err(Error::NumericalInstability {
                detail: format!(
                    "GenSymEig::factor generalized eigenvector {col} underflowed to zero"
                ),
            });
        }
    }

    Ok(GenSymEig {
        eigenvalues,
        eigenvectors: v,
    })
}

pub(super) fn reduce_gen_sym_eig(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    ord_a: bool,
    ord_b: bool,
    par: Par,
) -> Result<GenSymEig> {
    let n = a.nrows();
    if n > 2 && ord_a && ord_b && ordinary_b_diagonal(b)? {
        match reduce_ordinary(a, b, par) {
            Ok(Some(eig)) => return Ok(eig),
            Ok(None) | Err(Error::NumericalInstability { .. }) => {}
            Err(err) => return Err(err),
        }
    }
    reduce_equilibrated(a, b, par)
}

#[cfg(test)]
mod tests {
    use linearspan_blas::trsm_lower_left_in_place;
    use linearspan_core::{Error, Mat, Par, Workspace, frobenius_norm};

    use super::{DSYGST_NB, dsygs2_lower, dsygst_lower_in_place};
    use crate::Cholesky;

    fn make_sym_and_chol(n: usize) -> (Mat<f64>, Mat<f64>) {
        let a = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            (((lo * 37 + hi * 61 + lo * hi * 7 + 5) % 509) as f64 - 254.0) / 128.0
        });
        let b = Mat::from_fn(n, n, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            if i == j {
                2.5 + ((i % 7) as f64) * 0.125
            } else {
                (((lo * 19 + hi * 43 + 3) % 257) as f64 - 128.0) / (128.0 * n.max(8) as f64)
            }
        });
        let l = Cholesky::factor(b.as_ref())
            .unwrap()
            .lower_factor()
            .to_owned_mat();
        (a, l)
    }

    fn reference_two_trsm(a: &Mat<f64>, l: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        let mut ref_m = a.clone();
        let mut ws = Workspace::new();
        trsm_lower_left_in_place(l.as_ref(), ref_m.as_mut(), Par::Seq, &mut ws).unwrap();
        for j in 1..n {
            for i in 0..j {
                (ref_m[(i, j)], ref_m[(j, i)]) = (ref_m[(j, i)], ref_m[(i, j)]);
            }
        }
        trsm_lower_left_in_place(l.as_ref(), ref_m.as_mut(), Par::Seq, &mut ws).unwrap();
        ref_m
    }

    #[test]
    fn dsygs2_and_blocked_dsygst_match_two_trsm_preserve_poisoned_upper_and_0ulp_threads() {
        let sentinel_a = f64::from_bits(f64::NAN.to_bits() | 0x1357);
        let sentinel_l = f64::from_bits(f64::NAN.to_bits() | 0x2468);
        let sizes: &[usize] = if cfg!(miri) {
            &[1, 2, 15, 16, 17, 33]
        } else {
            &[
                1,
                2,
                3,
                15,
                16,
                17,
                31,
                32,
                33,
                DSYGST_NB - 1,
                DSYGST_NB,
                DSYGST_NB + 1,
                64,
                2 * DSYGST_NB - 1,
                2 * DSYGST_NB,
                2 * DSYGST_NB + 1,
                127,
                128,
                129,
            ]
        };

        for &n in sizes {
            let (a_full, l_full) = make_sym_and_chol(n);
            let ref_m = reference_two_trsm(&a_full, &l_full);
            let ref_norm = frobenius_norm(ref_m.as_ref()).unwrap().max(1.0);

            let mut a_poison = a_full.clone();
            let mut l_poison = l_full.clone();
            for j in 1..n {
                for i in 0..j {
                    a_poison[(i, j)] = sentinel_a;
                    l_poison[(i, j)] = sentinel_l;
                }
            }

            let mut a_unblk = a_poison.clone();
            dsygs2_lower(a_unblk.as_mut(), l_poison.as_ref()).unwrap();

            let mut a_blk_seq = a_poison.clone();
            let mut scratch = Mat::<f64>::zeros(n, n);
            let mut ws = Workspace::new();
            dsygst_lower_in_place(
                a_blk_seq.as_mut(),
                l_poison.as_ref(),
                scratch.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            let mut a_blk_par = a_poison.clone();
            dsygst_lower_in_place(
                a_blk_par.as_mut(),
                l_poison.as_ref(),
                scratch.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            let mut diff_sq_blk = 0.0_f64;
            let mut diff_sq_unblk = 0.0_f64;
            for j in 0..n {
                for i in 0..j {
                    assert_eq!(a_unblk[(i, j)].to_bits(), sentinel_a.to_bits());
                    assert_eq!(a_blk_seq[(i, j)].to_bits(), sentinel_a.to_bits());
                    assert_eq!(a_blk_par[(i, j)].to_bits(), sentinel_a.to_bits());
                }
                for i in j..n {
                    assert_eq!(
                        a_blk_seq[(i, j)].to_bits(),
                        a_blk_par[(i, j)].to_bits(),
                        "n={n} ({i},{j}) 1T vs 4T mismatch"
                    );
                    let db = a_blk_seq[(i, j)] - ref_m[(i, j)];
                    let du = a_unblk[(i, j)] - ref_m[(i, j)];
                    let mult = if i == j { 1.0 } else { 2.0 };
                    diff_sq_blk += mult * db * db;
                    diff_sq_unblk += mult * du * du;
                }
            }
            assert!(
                diff_sq_blk.sqrt() / ref_norm <= 1e-13,
                "n={n} blocked rel_err={:e}",
                diff_sq_blk.sqrt() / ref_norm
            );
            assert!(
                diff_sq_unblk.sqrt() / ref_norm <= 1e-13,
                "n={n} unblocked rel_err={:e}",
                diff_sq_unblk.sqrt() / ref_norm
            );
        }
    }

    #[test]
    fn dsygst_flushes_tiny_panel_products_and_fails_closed_on_overflow() {
        let n = DSYGST_NB + 5;
        let tiny = crate::scale_by_pow2_exp(1.0, -600);
        let mut a = Mat::<f64>::identity(n, n);
        let mut l = Mat::<f64>::identity(n, n);
        a[(1, 0)] = tiny;
        l[(DSYGST_NB + 1, 0)] = tiny;
        let mut scratch = Mat::<f64>::zeros(n, n);
        let mut ws = Workspace::new();
        dsygst_lower_in_place(a.as_mut(), l.as_ref(), scratch.as_mut(), Par::Seq, &mut ws).unwrap();
        assert_eq!(a[(DSYGST_NB + 1, 1)], 0.0);

        let mut a_ovf = Mat::<f64>::identity(n, n);
        let mut l_small = Mat::<f64>::identity(n, n);
        a_ovf[(0, 0)] = f64::MAX;
        l_small[(0, 0)] = 0.25;
        assert!(matches!(
            dsygst_lower_in_place(
                a_ovf.as_mut(),
                l_small.as_ref(),
                scratch.as_mut(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
    }
}
