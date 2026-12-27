//! Power-of-two equilibration for square linear systems.

use crate::scaled::{Scaled, ScaledScratch, sum_products, with_scaled};
use crate::{centered_rhs_shift, ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};
use linearspan_blas::{
    blas1::with_fma, trsm_lower_left_in_place, trsm_lower_t_left_in_place,
    trsm_unit_lower_left_in_place, trsm_upper_left_in_place, trsv_lower_in_place,
    trsv_lower_t_in_place, trsv_unit_lower_in_place, trsv_upper_in_place,
};
use linearspan_core::{
    Col, ColMut, ColRef, Error, Execution, Mat, MatMut, MatRef, Result, Workspace, auto_gemm_par,
    validate_finite_mat_named, validate_finite_slice_named,
};

/// Check the finite result of applying a power of two to a matrix entry.
/// A rounded subnormal can carry into the smallest normal, so include the boundary.
#[inline]
pub(crate) fn scaling_lost_bits(value: f64, scaled: f64, shift: i32) -> bool {
    shift < 0 && scaled.abs() <= f64::MIN_POSITIVE && scale_by_pow2_exp(scaled, -shift) != value
}

// Exponents of D*b, without forming the unshifted product.
fn range(values: impl Iterator<Item = (f64, i32)>) -> Option<(i32, i32)> {
    let (mut lo, mut hi) = (i32::MAX, i32::MIN);
    for (value, row) in values {
        if value != 0.0 {
            let e = ilog2_floor_pos(value) + row;
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

#[derive(Clone, Debug)]
pub(crate) enum SolveRange {
    // For an exactly diagonal system retain the original divisors in
    // place of wide scratch. Two rounded divisions by sqrt(d) can turn a
    // finite quotient into infinity or hide actual overflow.
    Diagonal(Vec<f64>),
    Factored {
        wide_coefficients: bool,
        wide_lower: bool,
        scratch: Option<ScaledScratch>,
    },
}

/// Conservative M-matrix inverse row-sum ceiling (`2^350`) for in-place single-triangle solves.
///
/// With centered scaled RHS entries `< 2^28` and `|col_exp(i) - shift| <= 574`, certifying
/// `||M(L_C)^{-1}||_inf < 2^350` and `||M(L_C)^{-T}||_inf < 2^350` guarantees every intermediate
/// stays `< 2^378 < 2^448` and every unscaled result stays `< 2^952 < f64::MAX` with dominant
/// magnitude `> 2^-857 > f64::MIN_POSITIVE`, so an in-place fast solve can never fail after
/// writing to `out`.
const MAX_SAFE_INV_GROWTH: f64 = pow2_f64(350);

/// Stack buffer ceiling for contiguous `f64` M-matrix growth probing inside `with_fma`.
const STACK_GROWTH_LEN: usize = 512;

const COEFF_MIN_BITS: u64 = (1023 - 224) << 52;
const COEFF_MAX_BITS: u64 = (1023 + 224) << 52;

#[inline(always)]
const fn coeff_is_wide(x: f64) -> bool {
    let bits = x.to_bits() & (u64::MAX >> 1);
    bits != 0 && bits.wrapping_sub(COEFF_MIN_BITS) >= COEFF_MAX_BITS - COEFF_MIN_BITS
}

#[inline(always)]
fn slice_has_wide_coeff(xs: &[f64]) -> bool {
    let (chunks, rem) = xs.as_chunks::<4>();
    let mut wide = false;
    for c in chunks {
        wide |=
            coeff_is_wide(c[0]) | coeff_is_wide(c[1]) | coeff_is_wide(c[2]) | coeff_is_wide(c[3]);
    }
    for &v in rem {
        wide |= coeff_is_wide(v);
    }
    wide
}

#[inline(always)]
fn lower_has_wide_coeff_col_major(data: &[f64], ld: usize, n: usize) -> bool {
    for j in 0..n {
        if slice_has_wide_coeff(&data[j * ld + j..j * ld + n]) {
            return true;
        }
    }
    false
}

/// 4-column blocked M-matrix inverse growth check (`||M(L)^{-1}||_inf` and `||M(L)^{-T}||_inf`)
/// on a strided column-major lower triangle `data` using contiguous scratch `u` (`u.len() == n`).
/// Must be called inside `with_fma`.
#[inline(always)]
fn lower_inverse_growth_col_major_4way(data: &[f64], ld: usize, u: &mut [f64]) -> bool {
    let n = u.len();
    u.fill(1.0);

    // Forward pass: solve M(L) u = 1 in 4-column panels.
    let mut j0 = 0_usize;
    while j0 + 4 <= n {
        let c0 = &data[j0 * ld..j0 * ld + n];
        let c1 = &data[(j0 + 1) * ld..(j0 + 1) * ld + n];
        let c2 = &data[(j0 + 2) * ld..(j0 + 2) * ld + n];
        let c3 = &data[(j0 + 3) * ld..(j0 + 3) * ld + n];

        let d0 = c0[j0].abs();
        if !d0.is_finite() || d0 <= 0.0 {
            return true;
        }
        let u0 = u[j0] / d0;
        if !u0.is_finite() || u0 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[j0] = u0;

        let d1 = c1[j0 + 1].abs();
        if !d1.is_finite() || d1 <= 0.0 {
            return true;
        }
        let u1 = c0[j0 + 1].abs().mul_add(u0, u[j0 + 1]) / d1;
        if !u1.is_finite() || u1 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[j0 + 1] = u1;

        let d2 = c2[j0 + 2].abs();
        if !d2.is_finite() || d2 <= 0.0 {
            return true;
        }
        let u2 = c1[j0 + 2]
            .abs()
            .mul_add(u1, c0[j0 + 2].abs().mul_add(u0, u[j0 + 2]))
            / d2;
        if !u2.is_finite() || u2 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[j0 + 2] = u2;

        let d3 = c3[j0 + 3].abs();
        if !d3.is_finite() || d3 <= 0.0 {
            return true;
        }
        let u3 = c2[j0 + 3].abs().mul_add(
            u2,
            c1[j0 + 3]
                .abs()
                .mul_add(u1, c0[j0 + 3].abs().mul_add(u0, u[j0 + 3])),
        ) / d3;
        if !u3.is_finite() || u3 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[j0 + 3] = u3;

        let tail = j0 + 4;
        if tail < n {
            let (cu, ru) = u[tail..n].as_chunks_mut::<4>();
            let (ca0, ra0) = c0[tail..n].as_chunks::<4>();
            let (ca1, ra1) = c1[tail..n].as_chunks::<4>();
            let (ca2, ra2) = c2[tail..n].as_chunks::<4>();
            let (ca3, ra3) = c3[tail..n].as_chunks::<4>();
            for ((((yv, v0), v1), v2), v3) in cu.iter_mut().zip(ca0).zip(ca1).zip(ca2).zip(ca3) {
                for k in 0..4 {
                    let t0 = v0[k].abs().mul_add(u0, yv[k]);
                    let t1 = v1[k].abs().mul_add(u1, t0);
                    let t2 = v2[k].abs().mul_add(u2, t1);
                    yv[k] = v3[k].abs().mul_add(u3, t2);
                }
            }
            for ((((yv, &v0), &v1), &v2), &v3) in ru.iter_mut().zip(ra0).zip(ra1).zip(ra2).zip(ra3)
            {
                let t0 = v0.abs().mul_add(u0, *yv);
                let t1 = v1.abs().mul_add(u1, t0);
                let t2 = v2.abs().mul_add(u2, t1);
                *yv = v3.abs().mul_add(u3, t2);
            }
        }
        j0 += 4;
    }
    for j in j0..n {
        let col = &data[j * ld..j * ld + n];
        let diag = col[j].abs();
        if !diag.is_finite() || diag <= 0.0 {
            return true;
        }
        let uj = u[j] / diag;
        if !uj.is_finite() || uj >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[j] = uj;
        for (slot, &lij) in u[j + 1..n].iter_mut().zip(&col[j + 1..n]) {
            *slot = lij.abs().mul_add(uj, *slot);
        }
    }

    // Backward pass: solve M(L)^T w = 1 in 4-column panels (reusing `u` as `w`).
    let mut i_end = n;
    while i_end >= 4 {
        let i0 = i_end - 4;
        let c0 = &data[i0 * ld..i0 * ld + n];
        let c1 = &data[(i0 + 1) * ld..(i0 + 1) * ld + n];
        let c2 = &data[(i0 + 2) * ld..(i0 + 2) * ld + n];
        let c3 = &data[(i0 + 3) * ld..(i0 + 3) * ld + n];
        let mut sum0 = 1.0_f64;
        let mut sum1 = 1.0_f64;
        let mut sum2 = 1.0_f64;
        let mut sum3 = 1.0_f64;
        if i_end < n {
            let (cw, rw) = u[i_end..n].as_chunks::<4>();
            let (ca0, ra0) = c0[i_end..n].as_chunks::<4>();
            let (ca1, ra1) = c1[i_end..n].as_chunks::<4>();
            let (ca2, ra2) = c2[i_end..n].as_chunks::<4>();
            let (ca3, ra3) = c3[i_end..n].as_chunks::<4>();
            let mut s0 = [0.0_f64; 4];
            let mut s1 = [0.0_f64; 4];
            let mut s2 = [0.0_f64; 4];
            let mut s3 = [0.0_f64; 4];
            for ((((vw, v0), v1), v2), v3) in cw.iter().zip(ca0).zip(ca1).zip(ca2).zip(ca3) {
                for k in 0..4 {
                    s0[k] = v0[k].abs().mul_add(vw[k], s0[k]);
                    s1[k] = v1[k].abs().mul_add(vw[k], s1[k]);
                    s2[k] = v2[k].abs().mul_add(vw[k], s2[k]);
                    s3[k] = v3[k].abs().mul_add(vw[k], s3[k]);
                }
            }
            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            let mut r2 = 0.0_f64;
            let mut r3 = 0.0_f64;
            for ((((&vw, &v0), &v1), &v2), &v3) in rw.iter().zip(ra0).zip(ra1).zip(ra2).zip(ra3) {
                r0 = v0.abs().mul_add(vw, r0);
                r1 = v1.abs().mul_add(vw, r1);
                r2 = v2.abs().mul_add(vw, r2);
                r3 = v3.abs().mul_add(vw, r3);
            }
            sum0 += ((s0[0] + s0[1]) + (s0[2] + s0[3])) + r0;
            sum1 += ((s1[0] + s1[1]) + (s1[2] + s1[3])) + r1;
            sum2 += ((s2[0] + s2[1]) + (s2[2] + s2[3])) + r2;
            sum3 += ((s3[0] + s3[1]) + (s3[2] + s3[3])) + r3;
        }
        let d3 = c3[i0 + 3].abs();
        let w3 = sum3 / d3;
        if !w3.is_finite() || w3 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        let d2 = c2[i0 + 2].abs();
        let w2 = c2[i0 + 3].abs().mul_add(w3, sum2) / d2;
        if !w2.is_finite() || w2 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        let d1 = c1[i0 + 1].abs();
        let w1 = c1[i0 + 2]
            .abs()
            .mul_add(w2, c1[i0 + 3].abs().mul_add(w3, sum1))
            / d1;
        if !w1.is_finite() || w1 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        let d0 = c0[i0].abs();
        let w0 = c0[i0 + 1].abs().mul_add(
            w1,
            c0[i0 + 2]
                .abs()
                .mul_add(w2, c0[i0 + 3].abs().mul_add(w3, sum0)),
        ) / d0;
        if !w0.is_finite() || w0 >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[i0] = w0;
        u[i0 + 1] = w1;
        u[i0 + 2] = w2;
        u[i0 + 3] = w3;
        i_end = i0;
    }
    for j in (0..i_end).rev() {
        let col = &data[j * ld..j * ld + n];
        let diag = col[j].abs();
        let mut sum = 1.0_f64;
        for (&lij, &wi) in col[j + 1..n].iter().zip(&u[j + 1..n]) {
            sum = lij.abs().mul_add(wi, sum);
        }
        let wj = sum / diag;
        if !wj.is_finite() || wj >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        u[j] = wj;
    }
    false
}

#[inline(always)]
fn lower_inverse_growth_generic_inner(factor: MatRef<'_, f64>, v: &mut [Scaled]) -> bool {
    let n = factor.nrows();
    for slot in &mut v[..n] {
        slot.mant = 1.0;
    }
    for j in 0..n {
        let diag = factor[(j, j)].abs();
        if !diag.is_finite() || diag <= 0.0 {
            return true;
        }
        let uj = v[j].mant / diag;
        if !uj.is_finite() || uj >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        v[j].mant = uj;
        for (i, slot) in v.iter_mut().enumerate().take(n).skip(j + 1) {
            slot.mant = factor[(i, j)].abs().mul_add(uj, slot.mant);
        }
    }

    for j in (0..n).rev() {
        let diag = factor[(j, j)].abs();
        if !diag.is_finite() || diag <= 0.0 {
            return true;
        }
        let mut sum = 1.0_f64;
        for (i, slot) in v.iter().enumerate().take(n).skip(j + 1) {
            sum = factor[(i, j)].abs().mul_add(slot.mant, sum);
        }
        let wj = sum / diag;
        if !wj.is_finite() || wj >= MAX_SAFE_INV_GROWTH {
            return true;
        }
        v[j].mant = wj;
    }
    false
}

fn lower_inverse_growth_exceeds(
    factor: MatRef<'_, f64>,
    scratch: Option<&ScaledScratch>,
) -> Result<bool> {
    let n = factor.nrows();
    if let Some((data, ld)) = factor.try_strided_col_major() {
        if n <= STACK_GROWTH_LEN {
            let mut u_stack = [0.0_f64; STACK_GROWTH_LEN];
            return Ok(with_fma(
                #[inline(always)]
                || lower_inverse_growth_col_major_4way(data, ld, &mut u_stack[..n]),
            ));
        }
        let mut u_heap = Vec::new();
        crate::reuse::reserve(&mut u_heap, n)?;
        u_heap.resize(n, 0.0);
        return Ok(with_fma(
            #[inline(always)]
            || lower_inverse_growth_col_major_4way(data, ld, &mut u_heap),
        ));
    }
    with_scaled(n, scratch, |v| {
        Ok(with_fma(
            #[inline(always)]
            || lower_inverse_growth_generic_inner(factor, v),
        ))
    })
}

impl SolveRange {
    pub(crate) fn diagonal(a: MatRef<'_, f64>) -> Result<Self> {
        let mut d = Vec::new();
        crate::reuse::reserve(&mut d, a.nrows())?;
        d.extend((0..a.nrows()).map(|i| a[(i, i)]));
        Ok(Self::Diagonal(d))
    }

    pub(crate) fn new(factor: MatRef<'_, f64>) -> Result<Self> {
        // Centered inputs have exponents in [-26,26]. Limit coefficients and
        // solved rows to exponents [-224,224) and [-448,448), respectively.
        // A product then has its low bit >= -776 and even a 64-bit slice
        // sum is < 2^736. Dividing by a pivot still fits in normal f64.
        // Check each triangular pass: a long chain can exceed these bounds
        // even if a single off-diagonal multiplication cannot.
        let wide_coefficients = with_fma(
            #[inline(always)]
            || slice_has_wide_coeff(factor.as_storage_slice()),
        );
        let scratch = ScaledScratch::for_rows(factor.nrows())?;
        let wide_lower =
            wide_coefficients || lower_inverse_growth_exceeds(factor, scratch.as_ref())?;
        Ok(Self::Factored {
            wide_coefficients,
            wide_lower,
            scratch,
        })
    }

    /// Lower-triangle-only specialization for [`crate::EquilibratedCholesky`], fusing the
    /// lower-triangle wide-coefficient scan and 4-column blocked M-matrix inverse growth check
    /// inside a single `with_fma` dispatch (`0` `libm::fma` calls).
    pub(crate) fn new_lower(factor: MatRef<'_, f64>) -> Result<Self> {
        let n = factor.nrows();
        let scratch = ScaledScratch::for_rows(n)?;
        if let Some((data, ld)) = factor.try_strided_col_major() {
            let (wide_coefficients, wide_lower) = if n <= STACK_GROWTH_LEN {
                let mut u_stack = [0.0_f64; STACK_GROWTH_LEN];
                with_fma(
                    #[inline(always)]
                    || {
                        let wide_c = lower_has_wide_coeff_col_major(data, ld, n);
                        let wide_l = wide_c
                            || lower_inverse_growth_col_major_4way(data, ld, &mut u_stack[..n]);
                        (wide_c, wide_l)
                    },
                )
            } else {
                let mut u_heap = Vec::new();
                crate::reuse::reserve(&mut u_heap, n)?;
                u_heap.resize(n, 0.0);
                with_fma(
                    #[inline(always)]
                    || {
                        let wide_c = lower_has_wide_coeff_col_major(data, ld, n);
                        let wide_l =
                            wide_c || lower_inverse_growth_col_major_4way(data, ld, &mut u_heap);
                        (wide_c, wide_l)
                    },
                )
            };
            return Ok(Self::Factored {
                wide_coefficients,
                wide_lower,
                scratch,
            });
        }
        Self::new(factor)
    }
}

fn diagonal(d: &[f64], b: impl Fn(usize) -> f64, mut set: impl FnMut(usize, f64)) -> Result<()> {
    let mut active = false;
    let mut nonzero = false;
    for (i, &diag) in d.iter().enumerate() {
        let rhs = b(i);
        let value = checked(rhs / diag)?;
        set(i, value);
        active |= rhs != 0.;
        nonzero |= value != 0.;
    }
    check_nonzero(!active || nonzero)
}

// Beyond the significand width, a substitution can erase a small
// RHS entry before two larger terms cancel.
const SIGNIFICAND: i32 = f64::MANTISSA_DIGITS as i32;

/// Stack staging ceiling for zero-allocation single-column triangular solves.
const STACK_STAGE_LEN: usize = 128;

/// Unscaling exponent ceiling guaranteeing `|y_i| in [2^-448, 2^448)` stays normal and finite.
const SAFE_UNSCALE_EXP: i64 = 574;

fn outside(x: f64) -> bool {
    x != 0. && !(pow2_f64(-448)..pow2_f64(448)).contains(&x.abs())
}

/// Orientation for single-triangle solves on `EquilibratedCholesky` (`C = D A D = L_C L_C^T`,
/// unscaled factor `L = D^{-1} L_C`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TriSolveKind {
    /// Solve `L X = B` via `L_C X = D B`.
    Lower,
    /// Solve `L^T X = B` via `L_C^T Y = B`, `X = D Y`.
    UpperT,
}

impl TriSolveKind {
    const fn label(self, suffix: &str) -> (&'static str, &str) {
        let base = match self {
            Self::Lower => "EquilibratedCholesky::solve_lower",
            Self::UpperT => "EquilibratedCholesky::solve_upper_t",
        };
        (base, suffix)
    }
}

#[inline]
fn diag_sqrt_quotient(rhs: f64, diag: f64) -> Result<f64> {
    if rhs == 0.0 {
        return Ok(0.0);
    }
    let q = Scaled::from(rhs).div(Scaled::from(diag).sqrt());
    checked(q.restore(0))
}

fn diagonal_sqrt_column(d: &[f64], b: impl Fn(usize) -> f64, dst: &mut [f64]) -> Result<()> {
    for commit in [false, true] {
        let mut active = false;
        let mut nonzero = false;
        for (i, &diag) in d.iter().enumerate() {
            let rhs = b(i);
            let value = diag_sqrt_quotient(rhs, diag)?;
            if commit {
                dst[i] = value;
            }
            active |= rhs != 0.0;
            nonzero |= value != 0.0;
        }
        if !commit {
            check_nonzero(!active || nonzero)?;
        }
    }
    Ok(())
}

fn diagonal_sqrt_matrix(d: &[f64], b: MatRef<'_, f64>, mut out: MatMut<'_, f64>) -> Result<()> {
    for commit in [false, true] {
        for j in 0..b.ncols() {
            let mut active = false;
            let mut nonzero = false;
            for (i, &diag) in d.iter().enumerate() {
                let rhs = b[(i, j)];
                let value = diag_sqrt_quotient(rhs, diag)?;
                if commit {
                    out[(i, j)] = value;
                }
                active |= rhs != 0.0;
                nonzero |= value != 0.0;
            }
            if !commit {
                check_nonzero(!active || nonzero)?;
            }
        }
    }
    Ok(())
}

/// The two factorizations differ in permutation, diagonal and upper triangle.
pub(crate) struct Solve<'a> {
    pub(crate) factor: MatRef<'a, f64>,
    pub(crate) rows: &'a [i32],
    pub(crate) cols: &'a [i32],
    // LU has P, unit L and packed U. Cholesky has L and its transpose.
    pub(crate) perm: Option<&'a [usize]>,
    pub(crate) limits: &'a SolveRange,
}

impl Solve<'_> {
    fn src(&self, i: usize) -> usize {
        self.perm.map_or(i, |p| p[i])
    }

    pub(crate) fn column(&self, b: impl Fn(usize) -> f64, dst: &mut [f64]) -> Result<()> {
        let (wide, scratch) = match self.limits {
            SolveRange::Diagonal(d) => return diagonal(d, b, |i, y| dst[i] = y),
            SolveRange::Factored {
                wide_coefficients,
                scratch,
                ..
            } => (*wide_coefficients, scratch.as_ref()),
        };
        let Some((lo, hi)) = range(self.rows.iter().enumerate().map(|(i, &e)| (b(i), e))) else {
            dst.fill(0.);
            return Ok(());
        };
        if hi - lo >= SIGNIFICAND || wide {
            return self.wide(b, dst, scratch);
        }

        let shift = centered_rhs_shift(lo, hi);
        for (i, x) in dst.iter_mut().enumerate() {
            let k = self.src(i);
            *x = scale_by_pow2_exp(b(k), self.rows[k] + shift);
        }
        if self.perm.is_some() {
            trsv_unit_lower_in_place(self.factor, dst)?;
        } else {
            trsv_lower_in_place(self.factor, dst)?;
        }
        if dst.iter().copied().any(outside) {
            return self.wide(b, dst, scratch);
        }
        if self.perm.is_some() {
            trsv_upper_in_place(self.factor, dst)?;
        } else {
            trsv_lower_t_in_place(self.factor, dst)?;
        }
        if dst.iter().copied().any(outside) {
            return self.wide(b, dst, scratch);
        }
        let mut nonzero = false;
        for (x, &e) in dst.iter_mut().zip(self.cols) {
            *x = checked(scale_by_pow2_exp(*x, e - shift))?;
            nonzero |= *x != 0.;
        }
        check_nonzero(nonzero)
    }

    pub(crate) fn matrix(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        par: Execution<'_>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let wide = match self.limits {
            SolveRange::Diagonal(d) => {
                for j in 0..b.ncols() {
                    diagonal(d, |i| b[(i, j)], |i, y| out[(i, j)] = y)?;
                }
                return Ok(());
            }
            SolveRange::Factored {
                wide_coefficients, ..
            } => *wide_coefficients,
        };
        let Some((lo, hi)) = range((0..b.ncols()).flat_map(|j| {
            self.rows
                .iter()
                .enumerate()
                .map(move |(i, &e)| (b[(i, j)], e))
        })) else {
            out.fill(0.);
            return Ok(());
        };
        if hi - lo >= SIGNIFICAND || wide {
            return self.by_column(b, out, ws);
        }
        let shift = centered_rhs_shift(lo, hi);
        for j in 0..b.ncols() {
            for i in 0..b.nrows() {
                let k = self.src(i);
                out[(i, j)] = scale_by_pow2_exp(b[(k, j)], self.rows[k] + shift);
            }
        }
        if !self.batch(out.reborrow_mut(), par, ws)? {
            return self.by_column(b, out, ws);
        }
        for j in 0..b.ncols() {
            let mut nonzero = false;
            for (i, &e) in self.cols.iter().enumerate() {
                out[(i, j)] = checked(scale_by_pow2_exp(out[(i, j)], e - shift))?;
                nonzero |= out[(i, j)] != 0.;
            }
            check_nonzero(nonzero || (0..b.nrows()).all(|i| b[(i, j)] == 0.))?;
        }
        Ok(())
    }

    // Check each substitution separately. Back substitution can hide
    // a tiny forward result that has already lost its low bits.
    fn batch(
        &self,
        mut out: MatMut<'_, f64>,
        par: Execution<'_>,
        ws: &mut Workspace,
    ) -> Result<bool> {
        fn within_range(x: MatRef<'_, f64>) -> bool {
            (0..x.ncols()).all(|j| (0..x.nrows()).all(|i| !outside(x[(i, j)])))
        }
        if self.perm.is_some() {
            trsm_unit_lower_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        } else {
            trsm_lower_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        }
        if !within_range(out.as_ref()) {
            return Ok(false);
        }
        if self.perm.is_some() {
            trsm_upper_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        } else {
            trsm_lower_t_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        }
        Ok(within_range(out.as_ref()))
    }

    /// Solve against identity columns without allocating a second matrix.
    /// Column j has a single nonzero row, so its input shift cancels rows[j].
    pub(crate) fn inverse(&self) -> Result<Mat<f64>> {
        let n = self.rows.len();
        let mut inv = Mat::try_zeros(n, n)?;
        let wide = match self.limits {
            SolveRange::Diagonal(d) => {
                for (i, &diag) in d.iter().enumerate() {
                    inv[(i, i)] = checked(1. / diag)?;
                }
                return Ok(inv);
            }
            SolveRange::Factored {
                wide_coefficients, ..
            } => *wide_coefficients,
        };
        if !wide {
            for i in 0..n {
                inv[(i, self.src(i))] = 1.;
            }
        }
        let par = auto_gemm_par(n, n, n);
        let batch = !wide && self.batch(inv.as_mut(), par.into(), &mut Workspace::new())?;
        let flat = inv
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "expected a column-major inverse".into(),
            })?;
        for (j, col) in flat.chunks_exact_mut(n).enumerate() {
            if batch {
                let mut nonzero = false;
                for (v, &e) in col.iter_mut().zip(self.cols) {
                    *v = checked(scale_by_pow2_exp(*v, e + self.rows[j]))?;
                    nonzero |= *v != 0.;
                }
                check_nonzero(nonzero)?;
            } else {
                self.column(|i| f64::from(i == j), col)?;
            }
        }
        if self.perm.is_none() {
            for j in 0..n {
                if inv[(j, j)] <= 0. {
                    return Err(Error::NumericalInstability {
                        detail: format!("equilibrated inverse has nonpositive diagonal at {j}"),
                    });
                }
                for i in j + 1..n {
                    inv[(j, i)] = inv[(i, j)];
                }
            }
        }
        Ok(inv)
    }

    fn by_column(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = b.nrows();
        if let Some(data) = out.try_as_col_major_slice_mut() {
            for (j, dst) in data.chunks_exact_mut(n).enumerate() {
                self.column(|i| b[(i, j)], dst)?;
            }
            return Ok(());
        }
        let frame = ws.try_scope(Workspace::bytes_for::<f64>(n)?)?;
        let (buf, _) = frame.try_alloc::<f64>(n)?;
        for j in 0..b.ncols() {
            self.column(|i| b[(i, j)], buf)?;
            for i in 0..n {
                out[(i, j)] = buf[i];
            }
        }
        Ok(())
    }

    // A reversible shift on input is insufficient: the smallest entry
    // can be divided below 2^-1074 or a forward update can exceed MAX.
    // Keep independent exponents until both substitutions are complete.
    fn wide(
        &self,
        b: impl Fn(usize) -> f64,
        dst: &mut [f64],
        scratch: Option<&ScaledScratch>,
    ) -> Result<()> {
        let n = dst.len();
        let l = self.factor;
        let lu = self.perm.is_some();
        let u = if lu { l } else { l.transpose() };
        with_scaled(n, scratch, |v| {
            for i in 0..n {
                let k = self.src(i);
                let rhs = Scaled::new(b(k), i64::from(self.rows[k]));
                let t = residual(rhs, l, i, 0..i, v);
                v[i] = if lu { t } else { t.div(l[(i, i)].into()) };
            }
            for i in (0..n).rev() {
                let t = residual(v[i], u, i, i + 1..n, v);
                v[i] = t.div(u[(i, i)].into());
            }
            let mut nonzero = false;
            for ((x, &y), &e) in dst.iter_mut().zip(v.iter()).zip(self.cols) {
                *x = checked(y.restore(e))?;
                nonzero |= *x != 0.;
            }
            check_nonzero(nonzero)
        })
    }

    #[inline]
    fn tri_row_exp(&self, kind: TriSolveKind, i: usize) -> i32 {
        match kind {
            TriSolveKind::Lower => self.rows[i],
            TriSolveKind::UpperT => 0,
        }
    }

    #[inline]
    fn tri_col_exp(&self, kind: TriSolveKind, i: usize) -> i32 {
        match kind {
            TriSolveKind::Lower => 0,
            TriSolveKind::UpperT => self.cols[i],
        }
    }

    #[inline]
    fn tri_safe_unscale(&self, kind: TriSolveKind, shift: i32) -> bool {
        match kind {
            TriSolveKind::Lower => {
                (-SAFE_UNSCALE_EXP..=SAFE_UNSCALE_EXP).contains(&(-i64::from(shift)))
            }
            TriSolveKind::UpperT => self.cols.iter().all(|&e| {
                (-SAFE_UNSCALE_EXP..=SAFE_UNSCALE_EXP).contains(&(i64::from(e) - i64::from(shift)))
            }),
        }
    }

    pub(crate) fn tri_vec_alloc(&self, kind: TriSolveKind, b: ColRef<'_, f64>) -> Result<Col<f64>> {
        let n = self.rows.len();
        if b.len() != n {
            let (base, suffix) = kind.label("rhs length");
            return Err(Error::DimensionMismatch {
                context: format!("{base} {suffix}"),
                expected: n,
                actual: b.len(),
            });
        }
        validate_finite_slice_named("b", b.as_slice())?;
        let mut out = Col::<f64>::try_zeros(n)?;
        self.tri_column(kind, |i| b[i], out.as_mut_slice())?;
        Ok(out)
    }

    pub(crate) fn tri_column_into(
        &self,
        kind: TriSolveKind,
        b: ColRef<'_, f64>,
        mut out: ColMut<'_, f64>,
    ) -> Result<()> {
        let n = self.rows.len();
        if b.len() != n {
            let (base, suffix) = kind.label("_into rhs length");
            return Err(Error::DimensionMismatch {
                context: format!("{base}{suffix}"),
                expected: n,
                actual: b.len(),
            });
        }
        if out.len() != n {
            let (base, suffix) = kind.label("_into out length");
            return Err(Error::DimensionMismatch {
                context: format!("{base}{suffix}"),
                expected: n,
                actual: out.len(),
            });
        }
        validate_finite_slice_named("b", b.as_slice())?;
        self.tri_column(kind, |i| b[i], out.as_mut_slice())
    }

    pub(crate) fn tri_mat_alloc(&self, kind: TriSolveKind, b: MatRef<'_, f64>) -> Result<Mat<f64>> {
        let n = self.rows.len();
        if b.nrows() != n {
            let (base, suffix) = kind.label("_mat rhs rows");
            return Err(Error::DimensionMismatch {
                context: format!("{base}{suffix}"),
                expected: n,
                actual: b.nrows(),
            });
        }
        validate_finite_mat_named("b", b)?;
        let mut out = Mat::<f64>::try_zeros(n, b.ncols())?;
        if b.ncols() == 0 {
            return Ok(out);
        }
        let par = auto_gemm_par(n, b.ncols(), n);
        let mut ws = Workspace::new();
        self.tri_matrix(kind, b, out.as_mut(), par.into(), &mut ws)?;
        Ok(out)
    }

    pub(crate) fn tri_matrix_into(
        &self,
        kind: TriSolveKind,
        b: MatRef<'_, f64>,
        out: MatMut<'_, f64>,
        par: Execution<'_>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = self.rows.len();
        let nrhs = b.ncols();
        if b.nrows() != n {
            let (base, suffix) = kind.label("_mat_into rhs rows");
            return Err(Error::DimensionMismatch {
                context: format!("{base}{suffix}"),
                expected: n,
                actual: b.nrows(),
            });
        }
        if out.nrows() != n {
            let (base, suffix) = kind.label("_mat_into out rows");
            return Err(Error::DimensionMismatch {
                context: format!("{base}{suffix}"),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            let (base, suffix) = kind.label("_mat_into out cols");
            return Err(Error::DimensionMismatch {
                context: format!("{base}{suffix}"),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        validate_finite_mat_named("b", b)?;
        if nrhs == 0 {
            return Ok(());
        }
        self.tri_matrix(kind, b, out, par, ws)
    }

    fn tri_column(
        &self,
        kind: TriSolveKind,
        b: impl Fn(usize) -> f64,
        dst: &mut [f64],
    ) -> Result<()> {
        self.tri_column_opt(kind, b, Some(dst))
    }

    fn tri_column_opt(
        &self,
        kind: TriSolveKind,
        b: impl Fn(usize) -> f64,
        dst: Option<&mut [f64]>,
    ) -> Result<()> {
        let n = self.rows.len();
        let (wide, scratch) = match self.limits {
            SolveRange::Diagonal(d) => {
                return match dst {
                    Some(dst) => diagonal_sqrt_column(d, b, dst),
                    None => {
                        let mut active = false;
                        let mut nonzero = false;
                        for (i, &diag) in d.iter().enumerate() {
                            let rhs = b(i);
                            let val = diag_sqrt_quotient(rhs, diag)?;
                            active |= rhs != 0.0;
                            nonzero |= val != 0.0;
                        }
                        check_nonzero(!active || nonzero)
                    }
                };
            }
            SolveRange::Factored {
                wide_coefficients,
                wide_lower,
                scratch,
            } => (*wide_coefficients || *wide_lower, scratch.as_ref()),
        };

        let Some((lo, hi)) = range((0..n).map(|i| (b(i), self.tri_row_exp(kind, i)))) else {
            if let Some(dst) = dst {
                dst.fill(0.0);
            }
            return Ok(());
        };
        let shift = centered_rhs_shift(lo, hi);
        if hi - lo >= SIGNIFICAND || wide || !self.tri_safe_unscale(kind, shift) {
            return self.tri_wide(kind, b, dst, scratch);
        }

        if n <= STACK_STAGE_LEN {
            let mut stage = [0.0_f64; STACK_STAGE_LEN];
            let buf = &mut stage[..n];
            for (i, slot) in buf.iter_mut().enumerate() {
                let bi = b(i);
                *slot = if bi == 0.0 {
                    0.0
                } else {
                    scale_by_pow2_exp(bi, self.tri_row_exp(kind, i) + shift)
                };
            }
            match kind {
                TriSolveKind::Lower => trsv_lower_in_place(self.factor, buf)?,
                TriSolveKind::UpperT => trsv_lower_t_in_place(self.factor, buf)?,
            }
            if buf.iter().copied().any(outside) {
                return self.tri_wide(kind, b, dst, scratch);
            }
            let mut nonzero = false;
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = checked(scale_by_pow2_exp(*slot, self.tri_col_exp(kind, i) - shift))?;
                nonzero |= *slot != 0.0;
            }
            check_nonzero(nonzero)?;
            if let Some(dst) = dst {
                dst.copy_from_slice(buf);
            }
            return Ok(());
        }

        let Some(dst) = dst else {
            return self.tri_wide(kind, b, None, scratch);
        };
        for (i, slot) in dst.iter_mut().enumerate() {
            let bi = b(i);
            *slot = if bi == 0.0 {
                0.0
            } else {
                scale_by_pow2_exp(bi, self.tri_row_exp(kind, i) + shift)
            };
        }
        match kind {
            TriSolveKind::Lower => trsv_lower_in_place(self.factor, dst)?,
            TriSolveKind::UpperT => trsv_lower_t_in_place(self.factor, dst)?,
        }
        if dst.iter().copied().any(outside) {
            return self.tri_wide(kind, b, Some(dst), scratch);
        }
        let mut nonzero = false;
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = checked(scale_by_pow2_exp(*slot, self.tri_col_exp(kind, i) - shift))?;
            nonzero |= *slot != 0.0;
        }
        check_nonzero(nonzero)
    }

    fn tri_matrix(
        &self,
        kind: TriSolveKind,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        par: Execution<'_>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let wide = match self.limits {
            SolveRange::Diagonal(d) => return diagonal_sqrt_matrix(d, b, out),
            SolveRange::Factored {
                wide_coefficients,
                wide_lower,
                ..
            } => *wide_coefficients || *wide_lower,
        };
        let n = b.nrows();
        let Some((lo, hi)) = range(
            (0..b.ncols())
                .flat_map(|j| (0..n).map(move |i| (b[(i, j)], self.tri_row_exp(kind, i)))),
        ) else {
            out.fill(0.0);
            return Ok(());
        };
        let shift = centered_rhs_shift(lo, hi);
        if hi - lo >= SIGNIFICAND || wide || !self.tri_safe_unscale(kind, shift) {
            return self.tri_by_column(kind, b, out, ws);
        }

        if n > 32 {
            ws.preallocate(linearspan_blas::blas3::gemm_workspace_bytes(
                n,
                b.ncols(),
                n,
                par,
            )?)?;
        }

        for j in 0..b.ncols() {
            for i in 0..n {
                let bij = b[(i, j)];
                out[(i, j)] = if bij == 0.0 {
                    0.0
                } else {
                    scale_by_pow2_exp(bij, self.tri_row_exp(kind, i) + shift)
                };
            }
        }
        match kind {
            TriSolveKind::Lower => {
                trsm_lower_left_in_place(self.factor, out.reborrow_mut(), par, ws)?
            }
            TriSolveKind::UpperT => {
                trsm_lower_t_left_in_place(self.factor, out.reborrow_mut(), par, ws)?
            }
        }
        let within_range = (0..out.ncols()).all(|j| (0..n).all(|i| !outside(out[(i, j)])));
        if !within_range {
            return self.tri_by_column(kind, b, out, ws);
        }
        for j in 0..b.ncols() {
            let mut nonzero = false;
            for i in 0..n {
                out[(i, j)] = checked(scale_by_pow2_exp(
                    out[(i, j)],
                    self.tri_col_exp(kind, i) - shift,
                ))?;
                nonzero |= out[(i, j)] != 0.0;
            }
            check_nonzero(nonzero || (0..n).all(|i| b[(i, j)] == 0.0))?;
        }
        Ok(())
    }

    fn tri_by_column(
        &self,
        kind: TriSolveKind,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = b.nrows();
        let nrhs = b.ncols();
        if nrhs > 1 {
            for j in 0..nrhs {
                self.tri_column_opt(kind, |i| b[(i, j)], None)?;
            }
        }
        if let Some(data) = out.try_as_col_major_slice_mut() {
            for (j, dst) in data.chunks_exact_mut(n).enumerate() {
                self.tri_column(kind, |i| b[(i, j)], dst)?;
            }
            return Ok(());
        }
        if n <= STACK_STAGE_LEN {
            let mut stage = [0.0_f64; STACK_STAGE_LEN];
            let buf = &mut stage[..n];
            for j in 0..nrhs {
                self.tri_column(kind, |i| b[(i, j)], buf)?;
                for (i, &val) in buf.iter().enumerate() {
                    out[(i, j)] = val;
                }
            }
            return Ok(());
        }
        let frame = ws.try_scope(Workspace::bytes_for::<f64>(n)?)?;
        let (buf, _) = frame.try_alloc::<f64>(n)?;
        for j in 0..nrhs {
            self.tri_column(kind, |i| b[(i, j)], buf)?;
            for (i, &val) in buf.iter().enumerate() {
                out[(i, j)] = val;
            }
        }
        Ok(())
    }

    fn tri_wide(
        &self,
        kind: TriSolveKind,
        b: impl Fn(usize) -> f64,
        dst: Option<&mut [f64]>,
        scratch: Option<&ScaledScratch>,
    ) -> Result<()> {
        let n = self.rows.len();
        let l = self.factor;
        with_scaled(n, scratch, |v| {
            match kind {
                TriSolveKind::Lower => {
                    for i in 0..n {
                        let rhs = Scaled::new(b(i), i64::from(self.rows[i]));
                        let t = residual(rhs, l, i, 0..i, v);
                        v[i] = t.div(l[(i, i)].into());
                    }
                }
                TriSolveKind::UpperT => {
                    let u = l.transpose();
                    for i in (0..n).rev() {
                        let rhs = Scaled::new(b(i), 0);
                        let t = residual(rhs, u, i, i + 1..n, v);
                        v[i] = t.div(u[(i, i)].into());
                    }
                }
            }
            let mut active = false;
            let mut nonzero = false;
            for (i, &y) in v.iter().enumerate() {
                active |= y.mant != 0.0;
                let val = checked(y.restore(self.tri_col_exp(kind, i)))?;
                nonzero |= val != 0.0;
            }
            check_nonzero(!active || nonzero)?;
            if let Some(dst) = dst {
                for (i, (slot, &y)) in dst.iter_mut().zip(v.iter()).enumerate() {
                    *slot = y.restore(self.tri_col_exp(kind, i));
                }
            }
            Ok(())
        })
    }
}

// Include the right-hand side in the same exact accumulation as the
// products. After cancellation even an omitted low window can dominate.
fn residual(
    rhs: Scaled,
    a: MatRef<'_, f64>,
    i: usize,
    j: std::ops::Range<usize>,
    x: &[Scaled],
) -> Scaled {
    let one = Scaled::from(1.);
    let terms = j.map(|k| [one, (-a[(i, k)]).into(), x[k]]);
    sum_products(std::iter::once([one, one, rhs]).chain(terms), None)
}

fn checked(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "equilibrated solve overflowed finite f64 range".to_owned(),
        });
    }
    Ok(x)
}

fn check_nonzero(nonzero: bool) -> Result<()> {
    if !nonzero {
        return Err(Error::NumericalInstability {
            detail: "equilibrated solve underflowed to zero".to_owned(),
        });
    }
    Ok(())
}
