//! Randomized truncated SVD ([`RandomizedSvd`]) and randomized symmetric eigendecomposition
//! ([`RandomizedSymEig`]) via QR-stabilized subspace iteration.
//!
//! Both factorizations use a stateless `Philox4x32-10` standard normal test matrix with pure
//! IEEE-754 inverse-CDF evaluation, exact power-of-two extreme-scale equilibration, reusable
//! zero-allocation factor buffers ([`RandomizedSvdBuffer`], [`RandomizedSymEigBuffer`]), and
//! deterministic `0`-ULP identical execution across `Par::Seq`, `Par::Auto`, and `Par::Threads(k)`.

mod prng;
mod svd;
mod symeig;

pub use svd::{RandomizedSvd, RandomizedSvdBuffer};
pub use symeig::{RandomizedSymEig, RandomizedSymEigBuffer};

use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace, validate_finite_mat_named};

use crate::scale_by_pow2_exp;

#[cfg(not(miri))]
const STRIP_ROWS: usize = 64;
#[cfg(miri)]
const STRIP_ROWS: usize = 16;

/// Scale `v` by $2^{\text{exp}}$ for an arbitrary `i64` exponent without `i32` wraparound.
#[inline]
fn scale_by_pow2_i64(v: f64, exp: i64) -> f64 {
    scale_by_pow2_exp(v, exp.clamp(-3000, 3000) as i32)
}

/// Return `true` when multi-stage randomized factorizations should enter a single Rayon batch.
#[inline]
fn should_batch_par(m: usize, n: usize, par: Par) -> bool {
    par.partition_budget() > 1 && m.saturating_mul(n) >= 16_384
}

/// Single-pass finiteness check and nonzero magnitude scan `(min_nz, max_abs)`.
///
/// Replays canonical column-major validation via [`validate_finite_mat_named`] if any entry is
/// `NaN` or infinite. All-zero matrices return `(f64::INFINITY, 0.0)`.
fn validate_and_scan_bounds(name: &str, a: MatRef<'_, f64>) -> Result<(f64, f64)> {
    const EXP_INF: u64 = 0x7ff0_0000_0000_0000;
    const ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;

    let scan_slice = |s: &[f64], lo: &mut u64, hi: &mut u64| {
        let (chunks, tail) = s.as_chunks::<8>();
        let (mut l, mut h) = ([*lo; 8], [*hi; 8]);
        for ch in chunks {
            for i in 0..8 {
                let v = ch[i].to_bits() & ABS_MASK;
                if v != 0 && v < l[i] {
                    l[i] = v;
                }
                if v > h[i] {
                    h[i] = v;
                }
            }
        }
        *lo = l.into_iter().fold(*lo, u64::min);
        *hi = h.into_iter().fold(*hi, u64::max);
        for &x in tail {
            let v = x.to_bits() & ABS_MASK;
            if v != 0 && v < *lo {
                *lo = v;
            }
            if v > *hi {
                *hi = v;
            }
        }
    };

    let (mut lo, mut hi) = (u64::MAX, 0_u64);
    if let Some(flat) = a
        .try_as_col_major_slice()
        .or_else(|| a.try_as_row_major_slice())
    {
        scan_slice(flat, &mut lo, &mut hi);
    } else if let Some((data, stride)) = a.try_strided_col_major() {
        for j in 0..a.ncols() {
            scan_slice(&data[j * stride..j * stride + a.nrows()], &mut lo, &mut hi);
        }
    } else if let Some((data, stride)) = a.try_strided_row_major() {
        for i in 0..a.nrows() {
            scan_slice(&data[i * stride..i * stride + a.ncols()], &mut lo, &mut hi);
        }
    } else {
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                let v = a[(i, j)].to_bits() & ABS_MASK;
                if v != 0 && v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
    }

    if hi >= EXP_INF {
        validate_finite_mat_named(name, a)?;
    }
    let min_nz = if lo == u64::MAX {
        f64::INFINITY
    } else {
        f64::from_bits(lo)
    };
    Ok((min_nz, f64::from_bits(hi)))
}

/// Evaluate $2^{\text{shift}} \cdot \frac{1}{2}(a_{ij} + a_{ji})$ without intermediate overflow or
/// subnormal rounding loss.
#[inline]
fn symmetric_entry_scaled(aij: f64, aji: f64, shift: i32) -> f64 {
    if aij == aji {
        scale_by_pow2_exp(aij, shift)
    } else if aij.abs() <= 1.0e300 && aji.abs() <= 1.0e300 {
        scale_by_pow2_exp(aij + aji, shift.saturating_sub(1))
    } else {
        scale_by_pow2_exp(0.5 * aij + 0.5 * aji, shift)
    }
}

/// Validate finiteness of all $n^2$ entries of square `a` and scan:
/// `(sym_min_nz, sym_max_abs, raw_max_abs, is_symmetric)`.
fn validate_and_scan_symmetric_bounds(a: MatRef<'_, f64>) -> Result<(f64, f64, f64, bool)> {
    let (_, raw_max_abs) = validate_and_scan_bounds("a", a)?;
    if raw_max_abs == 0.0 {
        return Ok((f64::INFINITY, 0.0, 0.0, true));
    }

    let n = a.nrows();
    let mut sym_min_nz = f64::INFINITY;
    let mut sym_max_abs = 0.0_f64;
    let mut is_symmetric = true;
    let min_sub = f64::from_bits(1);

    for j in 0..n {
        let diag = a[(j, j)].abs();
        if diag > 0.0 {
            sym_min_nz = sym_min_nz.min(diag);
            sym_max_abs = sym_max_abs.max(diag);
        }
        for i in (j + 1)..n {
            let aij = a[(i, j)];
            let aji = a[(j, i)];
            if aij == aji {
                let mag = aij.abs();
                if mag > 0.0 {
                    sym_min_nz = sym_min_nz.min(mag);
                    sym_max_abs = sym_max_abs.max(mag);
                }
            } else {
                is_symmetric = false;
                let mag = if aij.abs() <= 1.0e300 && aji.abs() <= 1.0e300 {
                    let sum = aij + aji;
                    if sum == 0.0 {
                        0.0
                    } else {
                        let half = (0.5 * sum).abs();
                        if half == 0.0 { min_sub } else { half }
                    }
                } else {
                    (0.5 * aij + 0.5 * aji).abs()
                };
                if mag > 0.0 {
                    sym_min_nz = sym_min_nz.min(mag);
                    sym_max_abs = sym_max_abs.max(mag);
                }
            }
        }
    }

    Ok((sym_min_nz, sym_max_abs, raw_max_abs, is_symmetric))
}

/// Workspace byte budget for a 64-row strip-streamed extreme-scale GEMM of shape
/// `(outer_rows x inner_cols) * (inner_cols x rhs_cols)`.
fn strip_gemm_workspace_bytes(
    outer_rows: usize,
    rhs_cols: usize,
    inner_cols: usize,
    par: Par,
) -> Result<usize> {
    let max_rb = STRIP_ROWS.min(outer_rows);
    let strip_elems = max_rb
        .checked_mul(inner_cols)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let strip_bytes = Workspace::bytes_for::<f64>(strip_elems)?;
    let gemm_bytes = gemm_workspace_bytes(max_rb, rhs_cols, inner_cols, par)?;
    strip_bytes
        .checked_add(gemm_bytes)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })
}

/// Apply `(2^shift * op_a) * x` into `out` via fixed-height row strips without allocating a full
/// scaled copy of `op_a`.
#[cold]
#[inline(never)]
fn strip_gemm_scaled_into(
    op_a: MatRef<'_, f64>,
    shift: i32,
    x: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let (outer_rows, inner_cols) = op_a.shape();
    let rhs_cols = x.ncols();
    let max_rb = STRIP_ROWS.min(outer_rows);
    let needed = strip_gemm_workspace_bytes(outer_rows, rhs_cols, inner_cols, par)?;
    let frame = ws.try_scope(needed)?;
    let (strip_buf, mut gemm_frame) = frame.try_alloc::<f64>(max_rb * inner_cols)?;
    let col_major = op_a.is_col_major();

    for r0 in (0..outer_rows).step_by(max_rb) {
        let rb = (outer_rows - r0).min(max_rb);
        let active = &mut strip_buf[..rb * inner_cols];
        let strip_mat = if col_major {
            for c in 0..inner_cols {
                let dst = &mut active[c * rb..(c + 1) * rb];
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = scale_by_pow2_exp(op_a[(r0 + i, c)], shift);
                }
            }
            MatRef::from_col_major_slice(active, rb, inner_cols)?
        } else {
            for i in 0..rb {
                let dst = &mut active[i * inner_cols..(i + 1) * inner_cols];
                for (c, slot) in dst.iter_mut().enumerate() {
                    *slot = scale_by_pow2_exp(op_a[(r0 + i, c)], shift);
                }
            }
            MatRef::from_row_major_slice(active, rb, inner_cols)?
        };
        gemm_into_with_frame(
            0.0,
            out.reborrow_mut().subrows_mut(r0, rb)?,
            1.0,
            strip_mat,
            x,
            par,
            gemm_frame.reborrow(),
        )?;
    }
    Ok(())
}

/// Apply `(2^shift * 0.5 * (a + a^T)) * x` into `out` via fixed-height row strips without
/// allocating an $n \times n$ symmetric copy of `a`.
#[cold]
#[inline(never)]
fn strip_gemm_symmetric_into(
    a: MatRef<'_, f64>,
    shift: i32,
    x: MatRef<'_, f64>,
    mut out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let n = a.nrows();
    let rhs_cols = x.ncols();
    let max_rb = STRIP_ROWS.min(n);
    let needed = strip_gemm_workspace_bytes(n, rhs_cols, n, par)?;
    let frame = ws.try_scope(needed)?;
    let (strip_buf, mut gemm_frame) = frame.try_alloc::<f64>(max_rb * n)?;

    for r0 in (0..n).step_by(max_rb) {
        let rb = (n - r0).min(max_rb);
        let active = &mut strip_buf[..rb * n];
        for i in 0..rb {
            let row_idx = r0 + i;
            let dst = &mut active[i * n..(i + 1) * n];
            for (c, slot) in dst.iter_mut().enumerate() {
                *slot = symmetric_entry_scaled(a[(row_idx, c)], a[(c, row_idx)], shift);
            }
        }
        let strip_mat = MatRef::from_row_major_slice(active, rb, n)?;
        gemm_into_with_frame(
            0.0,
            out.reborrow_mut().subrows_mut(r0, rb)?,
            1.0,
            strip_mat,
            x,
            par,
            gemm_frame.reborrow(),
        )?;
    }
    Ok(())
}

/// Scale caller-supplied `omega` by `2^shift` into column-major `dst`.
#[cold]
#[inline(never)]
fn copy_scaled_omega(omega: MatRef<'_, f64>, shift: i32, mut dst: MatMut<'_, f64>) {
    let (nrows, ncols) = omega.shape();
    for j in 0..ncols {
        for i in 0..nrows {
            dst[(i, j)] = scale_by_pow2_exp(omega[(i, j)], shift);
        }
    }
}

/// Fill `mat` with the leading orthonormal identity columns $I_{m \times k}$.
#[inline]
fn fill_identity_basis(mut mat: MatMut<'_, f64>) {
    mat.fill(0.0);
    let diag = mat.nrows().min(mat.ncols());
    for j in 0..diag {
        mat[(j, j)] = 1.0;
    }
}
