//! Real nonsymmetric Schur decomposition ($A = Z T Z^\top$, [`RealSchur`]) and Osborne-balanced
//! nonsymmetric eigenvalue solver ([`real_eigenvalues`]).
//!
//! - Isolate triangular rows/columns, then balance the active block by exact binary shifts
//!   before applying a centered power-of-two scale. A common shift must preserve every input.
//! - Reduce to upper Hessenberg form via blocked compact-WY panel reflections (`dgehrd`/`dlahr2`)
//!   with adaptive power-of-two tail panels and backward orthogonal basis accumulation (`dorghr`).
//! - Converge the upper Hessenberg matrix via Braman–Byers–Mathias Aggressive Early Deflation
//!   (`dlaqr3`) and tightly-coupled small-bulge multi-shift Francis QR (`dlaqr5`) with BLAS-3
//!   window updates, falling back cleanly to L1-windowed direct double-shift Francis QR (`dlahqr`)
//!   on small subblocks and `dlanv2`-equivalent canonical $2 \times 2$ block standardization.
//! - [`real_eigenvalues`] runs a true values-only Hessenberg + AED + multi-shift QR path that
//!   omits accumulating $Z$ and skips off-diagonal updates outside the active irreducible block.

mod aed;
mod balance;
mod dlahqr;
mod hessenberg;
mod qr_multishift;
#[cfg(test)]
mod tests;

pub(crate) use balance::Balance;
use balance::{osborne_balance_in_place, prescale};
use hessenberg::{hessenberg_workspace_bytes, reduce_to_hessenberg_in_frame};
use linearspan_blas::{
    apply_givens_cols, apply_givens_rows,
    blas1::with_fma,
    blas3::{gemm_into_with_frame, gemm_workspace_bytes},
    givens_rotation,
};
use linearspan_core::{
    Complex64, Error, Mat, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, auto_gemm_par,
    exact::scaled_triple_sum, validate_finite_mat_named,
};
use qr_multishift::{qr_multishift_workspace_bytes, schur_qr_driver_in_frame};

use crate::{
    centered_spectrum_shift, ilog2_floor_pos, reuse, scale_by_pow2_exp, spectral::internal_error,
    validate_non_empty_square_mat,
};

/// LAPACK `dlahqr` / `dlaqr0` exceptional Wilkinson shift constants.
const EXCEPTIONAL_DAT1: f64 = 0.75;
const EXCEPTIONAL_DAT2: f64 = -0.4375;

/// Canonical $2 \times 2$ Real Schur standardization output (`LAPACK dlanv2`).
#[derive(Debug, Clone, Copy)]
struct Schur2x2 {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    cs: f64,
    sn: f64,
    eig1: Complex64,
}

fn checked_scale(x: f64, k: i32) -> Result<f64> {
    let y = scale_by_pow2_exp(x, k);
    if y.is_finite() && (y != 0.0 || x == 0.0) {
        Ok(y)
    } else {
        Err(Error::NumericalInstability {
            detail: format!("RealSchur cannot represent {x:e} times 2^{k}"),
        })
    }
}

fn sqrt_abs((m, e): (f64, i32)) -> Result<f64> {
    checked_scale(scale_by_pow2_exp(m.abs(), e & 1).sqrt(), e >> 1)
}

/// Check against the original discriminant before replacing the block,
/// then against the returned eigenvalues after restoring original units.
fn verify_imaginary_part(b: f64, c: f64, expected: f64) -> Result<()> {
    let im = sqrt_abs(scaled_triple_sum([[b, c, 1.0]])?)?;
    if (im - expected).abs() > 8.0 * f64::EPSILON * expected {
        return Err(Error::NumericalInstability {
            detail: "RealSchur cannot represent both off-diagonals of a conjugate block accurately"
                .to_owned(),
        });
    }
    Ok(())
}

fn divide_scaled((m, e): (f64, i32), x: f64) -> Result<f64> {
    let ex = ilog2_floor_pos(x);
    checked_scale(m / scale_by_pow2_exp(x, -ex), e - ex)
}

/// Scale-invariant Ahues–Tisseur subdiagonal deflation test checking both normwise magnitude and
/// characteristic-polynomial coupling without overflowing `a - d`.
#[inline]
fn can_deflate_subdiag(
    a: f64,
    b_abs: f64,
    sub_abs: f64,
    d: f64,
    is_isolated_pair: bool,
) -> Result<bool> {
    if is_isolated_pair || sub_abs > f64::EPSILON * a.abs() + f64::EPSILON * d.abs() {
        return Ok(false);
    }
    let min_ord = crate::pow2_f64(-400);
    let max_ord = crate::pow2_f64(400);
    let peak = a.abs().max(d.abs()).max(b_abs);
    if peak <= max_ord {
        let prod = b_abs * sub_abs;
        let rhs = (f64::EPSILON * d.abs()) * (a - d).abs();
        if prod >= min_ord || rhs >= min_ord {
            let margin = 16.0 * f64::EPSILON * (prod + rhs);
            if prod + margin < rhs {
                return Ok(true);
            }
            if prod > rhs + margin {
                return Ok(false);
            }
        }
    }
    let signed_eps = if a >= d { f64::EPSILON } else { -f64::EPSILON };
    Ok(scaled_triple_sum([
        [b_abs, sub_abs, 1.0],
        [-d.abs(), a, signed_eps],
        [d.abs(), d, signed_eps],
    ])?
    .0 <= 0.0)
}

/// Copy an $m \times n$ matrix view `src` into a contiguous column-major slice `dst[..m * n]`
/// using per-column `copy_from_slice` whenever `src` has unit row stride.
#[inline]
pub(super) fn copy_view_to_col_major_slice(src: MatRef<'_, f64>, dst: &mut [f64]) {
    let (m, n) = src.shape();
    if m == 0 || n == 0 {
        return;
    }
    if let Some(flat) = src.try_as_col_major_slice() {
        dst[..m * n].copy_from_slice(flat);
    } else if let Some((data, cs)) = src.try_strided_col_major() {
        for (c, chunk) in dst[..m * n].chunks_exact_mut(m).enumerate() {
            chunk.copy_from_slice(&data[c * cs..c * cs + m]);
        }
    } else {
        for c in 0..n {
            for r in 0..m {
                dst[c * m + r] = src[(r, c)];
            }
        }
    }
}

/// Write a contiguous column-major slice `src[..m * n]` back into an $m \times n$ matrix view `dst`
/// using per-column `copy_from_slice` whenever `dst` has unit row stride.
#[inline]
pub(super) fn copy_col_major_slice_to_view(src: &[f64], mut dst: MatMut<'_, f64>) {
    let (m, n) = dst.shape();
    if m == 0 || n == 0 {
        return;
    }
    if let Some(flat) = dst.try_as_col_major_slice_mut() {
        flat.copy_from_slice(&src[..m * n]);
    } else {
        for (c, chunk) in src[..m * n].chunks_exact(m).enumerate() {
            if let Some(col) = dst.col_slice_mut(0, c, m) {
                col.copy_from_slice(chunk);
            } else {
                for (r, &v) in chunk.iter().enumerate() {
                    dst[(r, c)] = v;
                }
            }
        }
    }
}

/// Update `dst <- dst * u` in place (`dst` is $m \times k$, `u` is $k \times k$), packing `dst`
/// once into 64-byte-aligned contiguous `tmp_buf[..m * k]` and writing BLAS-3 GEMM output directly
/// into `dst` (avoiding a second strided writeback copy).
#[inline]
pub(super) fn gemm_right_in_place(
    mut dst: MatMut<'_, f64>,
    u: MatRef<'_, f64>,
    tmp_buf: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, k) = dst.shape();
    if m == 0 || k == 0 {
        return Ok(());
    }
    let buf = &mut tmp_buf[..m * k];
    copy_view_to_col_major_slice(dst.as_ref(), buf);
    let tmp_ref = MatRef::from_col_major_slice(buf, m, k)?;
    panel_gemm_with_frame(0.0, dst.reborrow_mut(), 1.0, tmp_ref, u, par, frame)
}

/// Update `dst <- u^T * dst` in place (`u` is $k \times k$, `dst` is $k \times n$), packing `dst`
/// once into 64-byte-aligned contiguous `tmp_buf[..k * n]` and writing BLAS-3 GEMM output directly
/// into `dst`.
#[inline]
pub(super) fn gemm_left_t_in_place(
    u: MatRef<'_, f64>,
    mut dst: MatMut<'_, f64>,
    tmp_buf: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (k, n) = dst.shape();
    if k == 0 || n == 0 {
        return Ok(());
    }
    let buf = &mut tmp_buf[..k * n];
    copy_view_to_col_major_slice(dst.as_ref(), buf);
    let tmp_ref = MatRef::from_col_major_slice(buf, k, n)?;
    panel_gemm_with_frame(
        0.0,
        dst.reborrow_mut(),
        1.0,
        u.transpose(),
        tmp_ref,
        par,
        frame,
    )
}

/// Internal panel BLAS-3 GEMM wrapper over a [`WorkspaceFrame`]: executes the full SIMD/parallel
/// `gemm_into_with_frame` fast path on ordinary/prescaled panels, and falls back to ordered FMA
/// (allowing harmless subnormal intermediates $< 2^{-1075}$ to flush to `0.0` while rejecting
/// genuine overflow) on ultra-wide `> 2000`-exponent inputs.
fn panel_gemm_with_frame(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let eff_par = if par == Par::Auto {
        auto_gemm_par(c.nrows(), a.ncols(), c.ncols())
    } else {
        par
    };
    match gemm_into_with_frame(beta, c.reborrow_mut(), alpha, a, b, eff_par, frame) {
        Ok(()) => Ok(()),
        Err(Error::NumericalInstability { .. }) => {
            panel_gemm_subnormal_fallback(beta, c, alpha, a, b)
        }
        Err(err) => Err(internal_error(err)),
    }
}

#[cold]
fn panel_gemm_subnormal_fallback(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let m = c.nrows();
    let n = c.ncols();
    let k_dim = a.ncols();
    with_fma(
        #[inline(always)]
        || {
            for j in 0..n {
                for i in 0..m {
                    let mut sum = 0.0_f64;
                    for p in 0..k_dim {
                        sum = a[(i, p)].mul_add(b[(p, j)], sum);
                    }
                    let val = if beta == 0.0 {
                        alpha * sum
                    } else {
                        alpha.mul_add(sum, beta * c[(i, j)])
                    };
                    if !val.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "RealSchur internal panel GEMM overflowed f64".to_owned(),
                        });
                    }
                    c[(i, j)] = val;
                }
            }
            Ok(())
        },
    )
}

/// Fast, overflow/underflow-immune $2 \times 2$ eigenvalue shift extractor `(r1_re, r1_im, r2_re, r2_im)`
/// for Francis QR origin shifts (`dlahqr`, `dlaqr0` exceptional shifts, and `dlaqr3` AED shifts).
///
/// Normalizes `[a, b, c, d]` by an exact power of two (`ilog2_floor_pos` + `scale_by_pow2_exp`)
/// so inputs across the entire finite `f64` range (`2^-1074 .. f64::MAX`) never overflow or flush
/// to zero while avoiding 2176-bit superaccumulator overhead on every QR iteration.
#[inline(always)]
pub(super) fn fast_shift_2x2(a: f64, b: f64, c: f64, d: f64) -> Result<(f64, f64, f64, f64)> {
    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "RealSchur encountered a non-finite shift block".to_owned(),
        });
    }
    if c == 0.0 || b == 0.0 {
        return Ok((a, 0.0, d, 0.0));
    }
    let peak = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if peak == 0.0 {
        return Ok((0.0, 0.0, 0.0, 0.0));
    }
    let (sa, sb, sc, sd, e) = if (crate::pow2_f64(-400)..=crate::pow2_f64(400)).contains(&peak) {
        (a, b, c, d, 0)
    } else {
        let exp = ilog2_floor_pos(peak);
        (
            scale_by_pow2_exp(a, -exp),
            scale_by_pow2_exp(b, -exp),
            scale_by_pow2_exp(c, -exp),
            scale_by_pow2_exp(d, -exp),
            exp,
        )
    };
    let mean = 0.5 * (sa + sd);
    let p = 0.5 * (sa - sd);
    let disc = p.mul_add(p, sb * sc);
    if disc >= 0.0 {
        let r = disc.sqrt();
        let r1 = mean + r.copysign(mean);
        let r2 = if r1 == 0.0 {
            0.0
        } else {
            sa.mul_add(sd, -(sb * sc)) / r1
        };
        if e == 0 {
            Ok((r1, 0.0, r2, 0.0))
        } else {
            Ok((scale_by_pow2_exp(r1, e), 0.0, scale_by_pow2_exp(r2, e), 0.0))
        }
    } else {
        let im = (-disc).sqrt();
        if e == 0 {
            Ok((mean, im, mean, -im))
        } else {
            let re_out = scale_by_pow2_exp(mean, e);
            let im_out = scale_by_pow2_exp(im, e);
            Ok((re_out, im_out, re_out, -im_out))
        }
    }
}

#[inline(always)]
fn try_solve_2x2_fast_ord(a: f64, b: f64, c: f64, d: f64, orthogonal: bool) -> Option<Schur2x2> {
    let min_ord = crate::pow2_f64(-400);
    let max_ord = crate::pow2_f64(400);
    let in_ord = |x: f64| x == 0.0 || (x.abs() >= min_ord && x.abs() <= max_ord);
    if !(in_ord(a) && in_ord(b) && in_ord(c) && in_ord(d)) {
        return None;
    }
    let real = |a, b, d, cs, sn| Schur2x2 {
        a,
        b,
        c: 0.0,
        d,
        cs,
        sn,
        eig1: Complex64::from_real(a),
    };
    let mean = a.midpoint(d);
    let (p_hi, p_lo) = linearspan_core::two_sum(0.5 * a, -0.5 * d);
    let (s_hi, s_lo) = linearspan_core::two_prod(p_hi, p_hi);
    let (bc_hi, bc_lo) = linearspan_core::two_prod(b, c);
    let (d1_hi, d1_lo) = linearspan_core::two_sum(s_hi, bc_hi);
    let cross = (2.0 * p_hi).mul_add(p_lo, p_lo * p_lo);
    let (delta_hi, delta_lo) = linearspan_core::two_sum(d1_hi, ((s_lo + bc_lo) + d1_lo) + cross);
    let disc_mag = s_hi + bc_hi.abs();
    if delta_hi.abs() <= 4096.0 * f64::EPSILON * disc_mag {
        return None;
    }
    if delta_hi > 0.0 {
        let tau = (delta_hi + delta_lo).sqrt();
        let large = mean + tau.copysign(mean);
        let (ad_hi, ad_lo) = linearspan_core::two_prod(a, d);
        let (det1_hi, det1_lo) = linearspan_core::two_sum(ad_hi, -bc_hi);
        let (det_hi, det_lo) = linearspan_core::two_sum(det1_hi, (ad_lo - bc_lo) + det1_lo);
        if large.abs() < min_ord
            || det_hi.abs() <= 4096.0 * f64::EPSILON * (ad_hi.abs() + bc_hi.abs())
        {
            return None;
        }
        let q0 = det_hi / large;
        let rem = large.mul_add(-q0, det_hi) + det_lo;
        let small = q0 + rem / large;
        if small != 0.0 && small.abs() < min_ord {
            return None;
        }
        let p = a.midpoint(-d);
        let (aa, dd) = if p.is_sign_negative() == mean.is_sign_negative() {
            (large, small)
        } else {
            (small, large)
        };
        if !orthogonal {
            return Some(real(aa, 0.0, dd, 1.0, 0.0));
        }
        let z = p + tau.copysign(p);
        let (cs, sn, _) = givens_rotation(z, c);
        Some(real(aa, b - c, dd, cs, sn))
    } else {
        if !((mean == 0.0 && a == -d) || mean.abs() >= min_ord) {
            return None;
        }
        let abs_hi = -delta_hi;
        let abs_lo = -delta_lo;
        let tau = (abs_hi + abs_lo).sqrt();
        if !orthogonal {
            return Some(Schur2x2 {
                a: mean,
                b: tau,
                c: -tau,
                d: mean,
                cs: 1.0,
                sn: 0.0,
                eig1: Complex64::new(mean, tau),
            });
        }
        if a == d {
            return Some(Schur2x2 {
                a: mean,
                b,
                c,
                d: mean,
                cs: 1.0,
                sn: 0.0,
                eig1: Complex64::new(mean, tau),
            });
        }
        let sigma = b + c;
        let diff = a - d;
        let (cos2, sin2, r) = givens_rotation(sigma, diff);
        let cs = (0.5 * (1.0 + cos2)).sqrt();
        let sn = -0.5 * sin2 / cs;
        let big = 0.5 * (b.abs() + c.abs() + r.abs());
        let q0 = abs_hi / big;
        let rem = big.mul_add(-q0, abs_hi) + abs_lo;
        let little = (q0 + rem / big).abs();
        if little < min_ord {
            return None;
        }
        let (x, y) = if (sigma >= 0.0) == (b > 0.0) {
            (big, little)
        } else {
            (little, big)
        };
        Some(Schur2x2 {
            a: mean,
            b: x.copysign(b),
            c: y.copysign(c),
            d: mean,
            cs,
            sn,
            eig1: Complex64::new(mean, tau),
        })
    }
}

/// Use the trace, determinant and discriminant instead of reading roots
/// from rounded rotations. Only a caller accumulating Z needs an
/// orthogonal transformation preserving the skew component b-c. For
/// shifts and eigenvalues alone, return the real diagonal or a balanced
/// conjugate pair even if the orthogonal block would be unrepresentable.
#[inline]
fn solve_2x2(a: f64, b: f64, c: f64, d: f64, orthogonal: bool) -> Result<Schur2x2> {
    if ![a, b, c, d].iter().all(|x| x.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: "RealSchur encountered a non-finite shift or diagonal block".to_owned(),
        });
    }
    let real = |a, b, d, cs, sn| Schur2x2 {
        a,
        b,
        c: 0.0,
        d,
        cs,
        sn,
        eig1: Complex64::from_real(a),
    };
    if c == 0.0 {
        return Ok(real(a, b, d, 1.0, 0.0));
    }
    if b == 0.0 {
        return Ok(real(d, -c, a, 0.0, 1.0));
    }

    // Execute the 106-bit double-double fast path inside `with_fma` so `two_prod` and `mul_add`
    // use single-instruction hardware FMA instead of software `libm::fma`.
    if let Some(fast) = with_fma(
        #[inline(always)]
        || try_solve_2x2_fast_ord(a, b, c, d, orthogonal),
    ) {
        return Ok(fast);
    }

    let delta = if a == d {
        scaled_triple_sum([[b, c, 1.0]])?
    } else {
        // Expanding (a-d)^2 / 4 preserves the sign near cancellation.
        // Applying the factors before accumulation could flush subnormals.
        scaled_triple_sum([[a, a, 0.25], [-a, d, 0.5], [d, d, 0.25], [b, c, 1.0]])?
    };
    let mean = a.midpoint(d);
    let tau = sqrt_abs(delta)?;
    if delta.0 >= 0.0 {
        // Choose the larger-magnitude root first. Vieta's relation
        // recovers the smaller one even for a nearly singular matrix.
        let large = checked_scale(mean + tau.copysign(mean), 0)?;
        let small = if large == 0.0 {
            if a != -d {
                return Err(Error::NumericalInstability {
                    detail: "RealSchur repeated root underflowed".to_owned(),
                });
            }
            0.0
        } else {
            divide_scaled(scaled_triple_sum([[a, d, 1.0], [-b, c, 1.0]])?, large)?
        };
        let p = a.midpoint(-d);
        let (aa, dd) = if p.is_sign_negative() == mean.is_sign_negative() {
            (large, small)
        } else {
            (small, large)
        };
        if !orthogonal {
            return Ok(real(aa, 0.0, dd, 1.0, 0.0));
        }
        let z = p + tau.copysign(p);
        let (cs, sn, _) = if z.is_finite() {
            givens_rotation(z, c)
        } else {
            givens_rotation(0.5 * p + 0.5 * tau.copysign(p), 0.5 * c)
        };
        return Ok(real(aa, checked_scale(b - c, 0)?, dd, cs, sn));
    }

    if mean == 0.0 && a != -d {
        return Err(Error::NumericalInstability {
            detail: "RealSchur conjugate pair real part underflowed".to_owned(),
        });
    }
    let (bb, cc, cs, sn) = if !orthogonal {
        (tau, -tau, 1.0, 0.0)
    } else if a == d {
        (b, c, 1.0, 0.0)
    } else {
        // A half-angle rotation equalizes the two diagonals. The larger
        // off-diagonal has magnitude (|b-c| + hypot(b+c,a-d))/2.
        // Recover the smaller one from b'c'=delta, avoiding cancellation.
        let e = ilog2_floor_pos(b.abs().max(c.abs()));
        let sigma = scale_by_pow2_exp(b + c, -e);
        let diff = if (a - d).is_finite() {
            scale_by_pow2_exp(a - d, -e)
        } else {
            scale_by_pow2_exp(a, -e) - scale_by_pow2_exp(d, -e)
        };
        let (cos2, sin2, r) = givens_rotation(sigma, diff);
        let cs = (0.5 * (1.0 + cos2)).sqrt();
        let sn = -0.5 * sin2 / cs;
        let big = checked_scale(
            0.5 * (scale_by_pow2_exp(b.abs(), -e) + scale_by_pow2_exp(c.abs(), -e) + r.abs()),
            e,
        )?;
        let little = divide_scaled(delta, big)?.abs();
        if little.is_subnormal() {
            verify_imaginary_part(big, little, tau)?;
        }

        let (x, y) = if (sigma >= 0.0) == (b > 0.0) {
            (big, little)
        } else {
            (little, big)
        };
        (x.copysign(b), y.copysign(c), cs, sn)
    };
    Ok(Schur2x2 {
        a: mean,
        b: bb,
        c: cc,
        d: mean,
        cs,
        sn,
        eig1: Complex64::new(mean, tau),
    })
}

/// Extract canonical blocks in diagonal order into `eigs` (`0` heap allocations when `eigs` has
/// capacity `>= n`), undoing the shift only on the active submatrix. Isolated eigenvalues stayed
/// in original units.
fn extract_unscaled_eigenvalues_into(
    t: MatRef<'_, f64>,
    lo: usize,
    hi: usize,
    global_shift: i32,
    eigs: &mut Vec<Complex64>,
) -> Result<()> {
    let n = t.nrows();
    eigs.clear();
    reuse::reserve(eigs, n)?;
    let mut i = 0;
    while i < n {
        let k = if (lo..hi).contains(&i) {
            -global_shift
        } else {
            0
        };
        let re = checked_scale(t[(i, i)], k)?;
        if i + 1 < n && t[(i + 1, i)] != 0.0 {
            let b = t[(i, i + 1)];
            let c = t[(i + 1, i)];
            if b == 0.0
                || b.signum() == c.signum()
                || !b.is_finite()
                || !c.is_finite()
                || t[(i, i)] != t[(i + 1, i + 1)]
            {
                return Err(Error::NumericalInstability {
                    detail: format!("RealSchur invalid block at {i}"),
                });
            }
            let (m, e) = scaled_triple_sum([[b, c, 1.0]])?;
            let im = sqrt_abs((m, e + 2 * k))?;
            eigs.push(Complex64::new(re, im));
            eigs.push(Complex64::new(re, -im));
            i += 2;
        } else {
            eigs.push(Complex64::from_real(re));
            i += 1;
        }
    }
    Ok(())
}

/// Recover an orthogonal basis after diagonal balancing using pre-allocated [`WorkspaceFrame`]
/// storage (`0` heap allocations).
fn restore_orthogonal_in_frame(
    a: MatRef<'_, f64>,
    t: &mut Mat<f64>,
    z: &mut Mat<f64>,
    eigs: &[Complex64],
    balance: &Balance,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<i32> {
    let n = t.nrows();
    let min = balance.powers.iter().copied().min().unwrap_or(0);
    let max = balance.powers.iter().copied().max().unwrap_or(0);
    let offset = centered_spectrum_shift(min, max);
    for i in 0..n {
        for j in 0..n {
            t[(i, j)] = checked_scale(z[(i, j)], balance.powers[i] + offset)?;
            z[(i, j)] = if balance.perm[j] == i { 1.0 } else { 0.0 };
        }
    }
    for k in 0..n {
        for i in (k + 1)..n {
            if t[(i, k)] == 0.0 {
                continue;
            }
            let (cs, sn, r) = givens_rotation(t[(k, k)], t[(i, k)]);
            t[(k, k)] = r;
            apply_givens_rows(t.as_mut().subcols_mut(k + 1, n - k - 1)?, k, i, cs, sn)?;
            apply_givens_cols(z.as_mut(), k, i, cs, sn)?;
        }
        if t[(k, k)] == 0.0 || !t[(k, k)].is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("RealSchur lost rank recovering column {k}"),
            });
        }
    }
    let mut norm = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            t[(i, j)] = a[(i, j)];
            norm = norm.max(a[(i, j)].abs());
        }
    }
    let shift = prescale(t, 0, n);
    let (tmp_slice, mut gemm_frame) = frame.try_alloc::<f64>(n * n)?;
    let mut tmp = MatMut::from_col_major_slice_mut(tmp_slice, n, n)?;
    panel_gemm_with_frame(
        0.0,
        tmp.reborrow_mut(),
        1.0,
        z.as_ref().transpose(),
        t.as_ref(),
        par,
        gemm_frame.reborrow(),
    )?;
    panel_gemm_with_frame(
        0.0,
        t.as_mut(),
        1.0,
        tmp.as_ref(),
        z.as_ref(),
        par,
        gemm_frame,
    )?;

    // Preserve the balanced roots, including the tiny subdiagonal
    // determined by b' c' = -im^2. Bound every change to U^T A U.
    let tolerance = scale_by_pow2_exp(norm, shift) * (32.0 * f64::EPSILON * n as f64);
    let replace = |slot: &mut f64, value: f64| -> Result<()> {
        if !(*slot - value).is_finite() || (*slot - value).abs() > tolerance {
            return Err(Error::NumericalInstability {
                detail: "RealSchur failed the orthogonal projection residual check".to_owned(),
            });
        }
        *slot = value;
        Ok(())
    };
    let mut k = 0;
    while k < n {
        let end = if eigs[k].im == 0.0 { k + 1 } else { k + 2 };
        if end == k + 2 {
            let j = k + 1;
            let (x, y, _) = givens_rotation(t[(k, j)] + t[(j, k)], t[(k, k)] - t[(j, j)]);
            let cs = (0.5 * (1.0 + x)).sqrt();
            let sn = -0.5 * y / cs;
            apply_givens_rows(t.as_mut(), k, j, cs, sn)?;
            apply_givens_cols(t.as_mut(), k, j, cs, sn)?;
            apply_givens_cols(z.as_mut(), k, j, cs, sn)?;
            let (p, q) = if t[(k, j)].abs() >= t[(j, k)].abs() {
                (k, j)
            } else {
                (j, k)
            };
            let im = checked_scale(eigs[k].im, shift)?;
            if t[(p, q)] == 0.0 {
                replace(&mut t[(p, q)], im)?;
            }
            let small = divide_scaled(scaled_triple_sum([[-im, im, 1.0]])?, t[(p, q)])?;
            replace(&mut t[(q, p)], small)?;
        }
        for j in k..end {
            replace(&mut t[(j, j)], checked_scale(eigs[j].re, shift)?)?;
            for i in end..n {
                replace(&mut t[(i, j)], 0.0)?;
            }
        }
        k = end;
    }
    Ok(shift)
}

/// Exact 64-byte aligned scratch budget in bytes for [`factor_schur_with_workspace`]
/// (`want_z == true`) or [`real_eigenvalues_with_workspace`] (`want_z == false`).
pub(crate) fn schur_workspace_bytes(n: usize, want_z: bool, par: Par) -> Result<usize> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let hess = hessenberg_workspace_bytes(n, want_z, par)?;
    let qr = qr_multishift_workspace_bytes(n, par)?;
    let restore = if want_z && n > 0 {
        let nn = n.checked_mul(n).ok_or_else(overflow)?;
        let mat_bytes = Workspace::bytes_for::<f64>(nn)?;
        let gemm_bytes = gemm_workspace_bytes(n, n, n, par)?;
        let perm_bytes = Workspace::bytes_for::<f64>(n)?;
        mat_bytes
            .checked_add(gemm_bytes)
            .ok_or_else(overflow)?
            .max(perm_bytes)
    } else {
        0
    };
    Ok(hess.max(qr).max(restore))
}

/// Zero-allocation reusable workspace-backed Real Schur decomposition driver writing into
/// caller-owned `(t, z, eigs, balance, ws)`. Performs strictly `0` heap allocations once buffers
/// and `ws` are warmed for dimension `n`.
pub(crate) fn factor_schur_with_workspace(
    a: MatRef<'_, f64>,
    t: &mut Mat<f64>,
    z: &mut Mat<f64>,
    eigs: &mut Vec<Complex64>,
    balance: &mut Balance,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_non_empty_square_mat("RealSchur::factor", a)?;
    validate_finite_mat_named("a", a)?;

    reuse::resize_mat(t, n, n)?;
    reuse::resize_mat(z, n, n)?;
    t.as_mut().copy_from(a)?;
    balance.reset(n)?;

    let (ilo, ihi) = osborne_balance_in_place(t, Some(balance));
    let balanced = balance.powers.iter().any(|&p| p != 0);
    let (lo, hi) = if balanced { (ilo, ihi) } else { (0, n) };
    let has_perm = !balanced && balance.perm.iter().enumerate().any(|(i, &j)| i != j);

    // Request only the workspace bytes actually needed for this matrix's balance/range regime.
    // Callers who pre-warmed `ws` with `schur_workspace_bytes(n, true, par)` satisfy all regimes
    // with `0` heap allocations, while owned `RealSchur::factor` avoids allocating and zeroing
    // the `n * n` balancing-restoration buffer when `balanced == false` (and the `3 * n * n`
    // small-block window buffer when `n <= DLAHQR_CROSSOVER && lo == 0 && hi == n`).
    let needed_bytes = if balanced {
        schur_workspace_bytes(n, true, par)?
    } else {
        let hess = hessenberg_workspace_bytes(n, true, par)?;
        let qr = if hi - lo <= dlahqr::DLAHQR_CROSSOVER && lo == 0 && hi == n {
            0
        } else {
            qr_multishift_workspace_bytes(n, par)?
        };
        let perm = if has_perm {
            Workspace::bytes_for::<f64>(n)?
        } else {
            0
        };
        hess.max(qr).max(perm)
    };
    if ws.capacity_bytes() == 0 && needed_bytes > 0 {
        *ws = Workspace::with_capacity_bytes(needed_bytes)?;
    }
    let mut frame = ws.try_scope(needed_bytes)?;

    if balanced {
        for j in 0..n {
            for i in 0..n {
                if i != j && (!(lo..hi).contains(&i) || !(lo..hi).contains(&j)) {
                    t[(i, j)] = 0.0;
                }
            }
        }
    }

    let global_shift = prescale(t, lo, hi);
    reduce_to_hessenberg_in_frame(t, lo, hi, true, Some(z), par, frame.reborrow())?;
    schur_qr_driver_in_frame(
        t.as_mut(),
        Some(z.as_mut()),
        lo,
        hi,
        true,
        par,
        frame.reborrow(),
    )?;

    // Extract eigenvalues before unscaling `t` so deep-subnormal imaginary parts never lose
    // precision to premature subdiagonal flushing.
    extract_unscaled_eigenvalues_into(t.as_ref(), lo, hi, global_shift, eigs)?;
    let global_shift = if balanced {
        restore_orthogonal_in_frame(a, t, z, eigs, balance, par, frame.reborrow())?
    } else {
        if balance.perm.iter().enumerate().any(|(i, &j)| i != j) {
            let (tmp, _) = frame.reborrow().try_alloc::<f64>(n)?;
            for j in 0..n {
                for i in 0..n {
                    tmp[balance.perm[i]] = z[(i, j)];
                }
                for (i, &val) in tmp.iter().enumerate() {
                    z[(i, j)] = val;
                }
            }
        }
        global_shift
    };

    if global_shift == 0 {
        if let Some(t_flat) = t.as_ref().try_as_col_major_slice() {
            if !t_flat.iter().all(|x| x.is_finite()) {
                return Err(Error::NumericalInstability {
                    detail: "RealSchur::factor Schur matrix T entry is non-finite".to_owned(),
                });
            }
        } else {
            for j in 0..n {
                for i in 0..n {
                    if !t[(i, j)].is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: "RealSchur::factor Schur matrix T entry is non-finite"
                                .to_owned(),
                        });
                    }
                }
            }
        }
        if let Some(z_flat) = z.as_ref().try_as_col_major_slice() {
            if let Some(idx) = z_flat.iter().position(|x| !x.is_finite()) {
                let i = idx % n;
                let j = idx / n;
                return Err(Error::NumericalInstability {
                    detail: format!(
                        "RealSchur::factor orthogonal basis entry ({i}, {j}) is non-finite"
                    ),
                });
            }
        } else {
            for j in 0..n {
                for i in 0..n {
                    if !z[(i, j)].is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "RealSchur::factor orthogonal basis entry ({i}, {j}) is non-finite"
                            ),
                        });
                    }
                }
            }
        }
    } else {
        for j in 0..n {
            for i in 0..n {
                t[(i, j)] = checked_scale(t[(i, j)], -global_shift)?;
                if !z[(i, j)].is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "RealSchur::factor orthogonal basis entry ({i}, {j}) is non-finite"
                        ),
                    });
                }
            }
        }
    }

    for (i, lambda) in eigs.iter().enumerate() {
        if lambda.im > 0.0 {
            verify_imaginary_part(t[(i, i + 1)], t[(i + 1, i)], lambda.im)?;
        }
    }
    Ok(())
}

/// Zero-allocation reusable workspace-backed values-only nonsymmetric eigenvalue driver writing
/// into caller-owned `(h_work, eigs, ws)`. Performs strictly `0` heap allocations once buffers
/// and `ws` are warmed for dimension `n`.
pub(crate) fn real_eigenvalues_with_workspace(
    a: MatRef<'_, f64>,
    h_work: &mut Mat<f64>,
    eigs: &mut Vec<Complex64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = validate_non_empty_square_mat("real_eigenvalues", a)?;
    validate_finite_mat_named("a", a)?;

    reuse::resize_mat(h_work, n, n)?;
    h_work.as_mut().copy_from(a)?;

    let (ilo, ihi) = osborne_balance_in_place(h_work, None);
    let global_shift = prescale(h_work, ilo, ihi);
    if ihi > ilo + 1 {
        let hess = hessenberg_workspace_bytes(n, false, par)?;
        let qr = if ihi - ilo <= dlahqr::DLAHQR_CROSSOVER && ilo == 0 && ihi == n {
            0
        } else {
            qr_multishift_workspace_bytes(n, par)?
        };
        let needed_bytes = hess.max(qr);
        if ws.capacity_bytes() == 0 && needed_bytes > 0 {
            *ws = Workspace::with_capacity_bytes(needed_bytes)?;
        }
        let mut frame = ws.try_scope(needed_bytes)?;
        reduce_to_hessenberg_in_frame(h_work, ilo, ihi, false, None, par, frame.reborrow())?;
        schur_qr_driver_in_frame(h_work.as_mut(), None, ilo, ihi, false, par, frame)?;
    }

    extract_unscaled_eigenvalues_into(h_work.as_ref(), ilo, ihi, global_shift, eigs)
}

/// Real Schur decomposition $A = Z T Z^\top$ of a real square nonsymmetric matrix
/// $A \in \mathbb{R}^{n \times n}$.
///
/// With the iteration budget proportional to the matrix dimension, the
/// full decomposition takes at most cubic time and quadratic storage.
///
/// - $Z \in \mathbb{R}^{n \times n}$ is orthogonal ($Z^\top Z = I_n$).
/// - $T \in \mathbb{R}^{n \times n}$ is quasi-upper-triangular with $1 \times 1$ blocks for real
///   eigenvalues and standardized $2 \times 2$ blocks ($\begin{bmatrix} a & b \\ c & a \end{bmatrix}$
///   with $b \cdot c < 0$) for complex-conjugate eigenvalue pairs $a \pm i \sqrt{-b c}$.
#[derive(Debug, Clone)]
pub struct RealSchur {
    t: Mat<f64>,
    z: Mat<f64>,
    eigs: Vec<Complex64>,
}

impl RealSchur {
    /// Compute the Real Schur decomposition $A = Z T Z^\top$ of a real non-empty square matrix `a`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is
    /// not square, [`Error::NonFiniteInput`] if `a` contains `NaN` or `±Inf`,
    /// [`Error::ConvergenceFailure`] if Francis QR iteration fails to converge, or
    /// [`Error::AllocationFailed`] / [`Error::NumericalInstability`] on allocation failure,
    /// unrepresentable output, or an inaccurate recovery of the orthogonal Schur form.
    pub fn factor(a: MatRef<'_, f64>) -> Result<Self> {
        let n = validate_non_empty_square_mat("RealSchur::factor", a)?;
        let mut t = Mat::<f64>::try_zeros(n, n)?;
        let mut z = Mat::<f64>::try_zeros(n, n)?;
        let mut eigs = Vec::new();
        reuse::reserve(&mut eigs, n)?;
        let mut balance = Balance::new();
        let mut ws = Workspace::new();
        factor_schur_with_workspace(
            a,
            &mut t,
            &mut z,
            &mut eigs,
            &mut balance,
            Par::Auto,
            &mut ws,
        )?;
        Ok(Self { t, z, eigs })
    }

    /// Quasi-upper-triangular Real Schur matrix $T$ ($n \times n$).
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatRef<'_, f64> {
        self.t.as_ref()
    }

    /// Orthogonal Schur vector matrix $Z$ ($n \times n$) satisfying $A = Z T Z^\top$.
    #[inline]
    #[must_use]
    pub fn z(&self) -> MatRef<'_, f64> {
        self.z.as_ref()
    }

    /// Complex eigenvalues of $A$ in diagonal Schur block order (conjugate pairs adjacent).
    #[inline]
    #[must_use]
    pub fn eigenvalues(&self) -> &[Complex64] {
        &self.eigs
    }

    /// Matrix dimension / eigenvalue count $n$.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.eigs.len()
    }

    /// Returns `true` if empty (always `false` for validated non-empty matrices).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.eigs.is_empty()
    }
}

/// Compute all complex eigenvalues of a real non-empty square matrix $A \in \mathbb{R}^{n \times n}$
/// via permutation isolation, exact power-of-two Osborne diagonal balancing (`dgebal`),
/// centered scaling, blocked Householder reduction to upper Hessenberg form, and multi-shift
/// Francis QR iteration with Aggressive Early Deflation (without accumulating Schur vectors $Z$).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `a` is empty, [`Error::DimensionMismatch`] if `a` is not
/// square, [`Error::NonFiniteInput`] if `a` contains non-finite values,
/// [`Error::ConvergenceFailure`] if Francis QR fails to converge, or
/// [`Error::AllocationFailed`] / [`Error::NumericalInstability`].
pub fn real_eigenvalues(a: MatRef<'_, f64>) -> Result<Vec<Complex64>> {
    let n = validate_non_empty_square_mat("real_eigenvalues", a)?;
    let mut h_work = Mat::<f64>::try_zeros(n, n)?;
    let mut eigs = Vec::new();
    reuse::reserve(&mut eigs, n)?;
    let mut ws = Workspace::new();
    real_eigenvalues_with_workspace(a, &mut h_work, &mut eigs, Par::Auto, &mut ws)?;
    Ok(eigs)
}
