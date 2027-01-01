//! Overflow/underflow-safe Householder reflector generation and BLAS-3 compact-WY block
//! reflector construction & left application ($Q = I - V T V^\top$).
//!
//! # Storage Convention
//!
//! - [`householder_reflector`] constructs $H = I - \tau v v^\top$ annihilating `x[1..]`,
//!   sets `x[0] = 1.0` so `x` holds the full reflector vector $v = [1, v_{\text{tail}}]^\top$,
//!   and returns `(beta, tau)` with `tau == 0.0` whenever `x[1..]` is all zeros.
//! - [`build_block_householder_t`], [`apply_block_householder_left_in_place`], and
//!   [`apply_block_householder_transpose_left_in_place`] treat the $m \times k$ ($m \ge k$)
//!   reflector matrix `v` as **unit lower trapezoidal** (implicit `1.0` on the diagonal
//!   $V_{jj} = 1$ and implicit `0.0` above the diagonal $V_{ij} = 0$ for $i < j$). This
//!   accepts both standalone unit-lower matrices and in-place QR panels whose upper triangle
//!   already stores $R$ without copying.

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, exact_pow2_scale,
    l2_norm, validate_square_mat,
};

use crate::blas1::{transpose_tile_col_to_row, with_fma};
use crate::blas2::gemv_panel_into;
use crate::blas3::gemm_workspace_bytes;
use crate::simd::{axpy_scalar_4way, gemm_dispatch_with_frame};

const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

const HI_THRESH: f64 = pow2_f64(400);
const LO_THRESH: f64 = pow2_f64(-400);
const SCALE_DOWN_600: f64 = pow2_f64(-600);
const SCALE_UP_600: f64 = pow2_f64(600);

/// Construct an overflow- and underflow-safe Householder reflector $H = I - \tau v v^\top$
/// mapping `x` to $\beta e_0 = [\beta, 0, \dots, 0]^\top$.
///
/// Uses exact power-of-two rescaling ([`exact_pow2_scale`]) and [`l2_norm`] so inputs across
/// the entire finite `f64` range (from subnormals `f64::from_bits(1)` up to `1e308`) avoid
/// intermediate overflow, underflow, and mantissa distortion.
///
/// On return:
/// - `x[0]` is set to `1.0` (when `!x.is_empty()`), and `x[1..]` stores the essential tail
///   $v_{\text{tail}}$ so `x` equals the full reflector vector $v$.
/// - Returns `(beta, tau)` where `tau == 0.0` whenever `x.len() <= 1` or `x[1..]` is all zero,
///   and `tau in [1.0, 2.0]` otherwise, with $\beta = -\operatorname{copysign}(\|x\|_2, x_0)$.
/// - Callers performing in-place QR may immediately write `x[0] = beta` into the diagonal of
///   $R$ and pass the panel directly to [`build_block_householder_t`] and
///   [`apply_block_householder_left_in_place`], which treat $V$ as unit lower trapezoidal.
#[must_use]
pub fn householder_reflector(x: &mut [f64]) -> (f64, f64) {
    if x.is_empty() {
        return (0.0, 0.0);
    }
    if x.len() == 1 {
        let beta = x[0];
        x[0] = 1.0;
        return (beta, 0.0);
    }

    let alpha_raw = x[0];
    if alpha_raw.is_nan() {
        x[0] = 1.0;
        return (f64::NAN, f64::NAN);
    }
    if x[1..].iter().all(|&v| v == 0.0) {
        x[0] = 1.0;
        return (alpha_raw, 0.0);
    }

    let mut norm = l2_norm(x);
    if norm.is_nan() {
        x[0] = 1.0;
        return (f64::NAN, f64::NAN);
    }
    // The norm also bounds max |x_i| between norm/sqrt(n) and norm.
    // Avoid a second peak scan in the ordinary range, using n rather
    // than sqrt(n) to leave slack for rounding (n >= 2).
    let scale_probe = if norm >= HI_THRESH || norm <= LO_THRESH * (x.len() as f64) {
        x.iter().fold(0.0_f64, |p, v| p.max(v.abs()))
    } else {
        norm
    };
    if !scale_probe.is_finite() {
        x[0] = 1.0;
        return (f64::INFINITY.copysign(-alpha_raw), f64::NAN);
    }

    // Exact power-of-two rescaling into a safe middle exponent window with zero mantissa loss.
    let mut deep_subnormal = false;
    let mut unscale_pow2: Option<f64> = None;

    if scale_probe > HI_THRESH {
        let p2 = exact_pow2_scale(scale_probe);
        let inv_p2 = 1.0 / p2;
        for v in x.iter_mut() {
            *v *= inv_p2;
        }
        unscale_pow2 = Some(p2);
    } else if scale_probe < LO_THRESH {
        // Use exact_pow2_scale when reciprocal fits in normal f64; use 2-step 2^600 for deep subnormals.
        let p2 = exact_pow2_scale(scale_probe);
        if p2 >= pow2_f64(-1020) {
            let inv_p2 = 1.0 / p2;
            for v in x.iter_mut() {
                *v *= inv_p2;
            }
            unscale_pow2 = Some(p2);
        } else {
            // Two applications of 2^600 lift even 2^-1074 up to 2^126 with zero rounding.
            for v in x.iter_mut() {
                *v = (*v * SCALE_UP_600) * SCALE_UP_600;
            }
            deep_subnormal = true;
        }
    }

    if deep_subnormal || unscale_pow2.is_some() {
        norm = l2_norm(x);
    }
    let alpha = x[0];
    let beta_scaled = -norm.copysign(alpha);
    let denom = alpha - beta_scaled;
    let tau = (beta_scaled - alpha) / beta_scaled;
    let inv_denom = 1.0 / denom;

    x[0] = 1.0;
    for v in &mut x[1..] {
        *v *= inv_denom;
    }

    let beta = if let Some(p2) = unscale_pow2 {
        beta_scaled * p2
    } else if deep_subnormal {
        (beta_scaled * SCALE_DOWN_600) * SCALE_DOWN_600
    } else {
        beta_scaled
    };

    (beta, tau)
}

/// Build the $k \times k$ upper-triangular compact-WY factor $T$ for the block Householder
/// reflector $Q = H_0 H_1 \cdots H_{k-1} = I - V T V^\top$ (LAPACK `dlarft`, forward
/// columnwise).
///
/// Treats `v` ($m \times k$, $m \ge k$) as unit lower trapezoidal (implicit `1.0` on diagonal,
/// implicit `0.0` above diagonal) and writes all entries of `t_out` (zeroing the strict lower
/// triangle). Performs strictly `0` heap allocations after [`Workspace`] warm-up.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `t_out` is not square (`k x k`), `v.ncols() != k`,
/// `taus.len() != k`, or `v.nrows() < k`, or [`Error::AllocationFailed`] if workspace growth
/// fails.
pub fn build_block_householder_t(
    v: MatRef<'_, f64>,
    taus: &[f64],
    mut t_out: MatMut<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let k = validate_square_mat(t_out.as_ref())?;
    if v.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "build_block_householder_t v.ncols".to_owned(),
            expected: k,
            actual: v.ncols(),
        });
    }
    if taus.len() != k {
        return Err(Error::DimensionMismatch {
            context: "build_block_householder_t taus length".to_owned(),
            expected: k,
            actual: taus.len(),
        });
    }
    let m = v.nrows();
    if m < k {
        return Err(Error::DimensionMismatch {
            context: "build_block_householder_t v.nrows must be >= v.ncols".to_owned(),
            expected: k,
            actual: m,
        });
    }
    if k == 0 {
        return Ok(());
    }

    let z_bytes = Workspace::bytes_for::<f64>(k)?;
    let tail_bytes = if v.is_col_major() {
        0
    } else {
        Workspace::bytes_for::<f64>(m)?
    };
    let frame = ws.try_scope(z_bytes.checked_add(tail_bytes).ok_or(
        Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        },
    )?)?;
    let (z_buf, frame) = frame.try_alloc::<f64>(k)?;
    let (v_tail_buf, _) = if tail_bytes > 0 {
        frame.try_alloc::<f64>(m)?
    } else {
        frame.try_alloc::<f64>(0)?
    };

    for (j, &tau_j) in taus.iter().enumerate() {
        for i in (j + 1)..k {
            t_out[(i, j)] = 0.0;
        }
        t_out[(j, j)] = tau_j;
        if j == 0 {
            continue;
        }
        if tau_j == 0.0 {
            for r in 0..j {
                t_out[(r, j)] = 0.0;
            }
            continue;
        }

        // z = -tau_j * V[:, 0..j]^T * v_j, accounting for implicit V[j, j] = 1 and V[0..j, j] = 0.
        let z = &mut z_buf[..j];
        for (r, zr) in z.iter_mut().enumerate() {
            *zr = -tau_j * v[(j, r)];
        }
        let tail_len = m - j - 1;
        if tail_len > 0 {
            let v_bot_left = v.submatrix(j + 1, 0, tail_len, j)?;
            let v_tail_view = v.submatrix(j + 1, j, tail_len, 1)?;
            if let Some(v_tail_slice) = v_tail_view.try_as_col_major_slice() {
                gemv_panel_into(1.0, z, -tau_j, v_bot_left.transpose(), v_tail_slice)?;
            } else {
                let scratch_tail = &mut v_tail_buf[..tail_len];
                for (idx, slot) in scratch_tail.iter_mut().enumerate() {
                    *slot = v[(j + 1 + idx, j)];
                }
                gemv_panel_into(1.0, z, -tau_j, v_bot_left.transpose(), scratch_tail)?;
            }
        }

        // T[0..j, j] = T[0..j, 0..j] * z (T[0..j, 0..j] is upper triangular).
        if t_out.as_ref().is_col_major() {
            let (source, mut output) = t_out.reborrow_mut().split_at_col_mut(j)?;
            if let Some((cols, stride)) = source.as_ref().try_strided_col_major()
                && let Some(column) = output.col_slice_mut(0, 0, j)
            {
                // Stream each prefix once. Each row accumulates the same FMA
                // sequence, including signed zero and non-finite coefficients.
                with_fma(
                    #[inline(always)]
                    || {
                        column.fill(0.0);
                        for (c, &zc) in z.iter().enumerate() {
                            axpy_scalar_4way(
                                zc,
                                &cols[c * stride..c * stride + c + 1],
                                &mut column[..=c],
                            );
                        }
                    },
                );

                continue;
            }
        }
        for r in 0..j {
            let mut sum = 0.0_f64;
            for (c, &zc) in z.iter().enumerate().skip(r) {
                sum = t_out[(r, c)].mul_add(zc, sum);
            }
            t_out[(r, j)] = sum;
        }
    }
    Ok(())
}

// Process four consecutive source rows per destination pass, keeping
// each right-hand side in a register through the four ordered FMAs.
// Zero coefficients still participate (signed zero, non-finite inputs).
// The caller checks n > 0 and passes whole rows of width n.
#[inline(always)]
fn wy_rows(dst: &mut [f64], src: &[f64], coefficient: impl Fn(usize) -> f64) {
    let n = dst.len();
    let count = src.len() / n;
    let mut p = 0;
    while p + 4 <= count {
        let rows = &src[p * n..(p + 4) * n];
        let (a, rows) = rows.split_at(n);
        let (b, rows) = rows.split_at(n);
        let (c, d) = rows.split_at(n);
        let w0 = coefficient(p);
        let w1 = coefficient(p + 1);
        let w2 = coefficient(p + 2);
        let w3 = coefficient(p + 3);
        for i in 0..n {
            let x = w0.mul_add(a[i], dst[i]);
            let y = w1.mul_add(b[i], x);
            let z = w2.mul_add(c[i], y);
            dst[i] = w3.mul_add(d[i], z);
        }
        p += 4;
    }
    for (idx, row) in src[p * n..].chunks_exact(n).enumerate() {
        axpy_scalar_4way(coefficient(p + idx), row, dst);
    }
}

/// Sufficient scratch in bytes to build a compact-WY block with `m` rows
/// and `k` reflectors and then apply it (or its transpose) to `n` columns.
/// The same workspace is reused for both operations. This includes copying
/// strided reflector tails when building the triangular factor.
///
/// StatOxide rolling QR and the risk-model spectral solvers can reserve
/// scratch before entering a sequence of same-sized factorizations.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] when `m < k` or
/// [`Error::AllocationFailed`] if the byte count overflows.
pub fn block_householder_workspace_bytes<'exec>(
    m: usize,
    k: usize,
    n: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    if m < k {
        return Err(Error::DimensionMismatch {
            context: "block Householder rows".to_owned(),
            expected: k,
            actual: m,
        });
    }
    if k == 0 {
        return Ok(0);
    }
    let build = Workspace::bytes_for::<f64>(k)?
        .checked_add(Workspace::bytes_for::<f64>(m)?)
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    if n == 0 {
        return Ok(build);
    }
    Ok(build.max(par.into().run(|par| apply_storage(m, k, n, par))?))
}

#[inline]
fn apply_storage(m: usize, k: usize, n: usize, par: Par) -> Result<usize> {
    let w_elems = k.checked_mul(n).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let w_bytes = Workspace::bytes_for::<f64>(w_elems)?;
    let tail_rows = m - k;
    let gemm1_bytes = gemm_workspace_bytes(k, n, tail_rows, par)?;
    let gemm2_bytes = gemm_workspace_bytes(tail_rows, n, k, par)?;
    let total_bytes = w_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(gemm1_bytes.max(gemm2_bytes)))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;

    Ok(total_bytes)
}

/// Shared BLAS-3 compact-WY left apply implementing both:
/// - `transpose_t == false`: $C \leftarrow (I - V T V^\top) C$
/// - `transpose_t == true`:  $C \leftarrow (I - V T^\top V^\top) C$
fn apply_block_householder_left_impl(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    c: MatMut<'_, f64>,
    transpose_t: bool,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let k = validate_square_mat(t)?;
    if v.ncols() != k {
        return Err(Error::DimensionMismatch {
            context: "apply_block_householder v.ncols".to_owned(),
            expected: k,
            actual: v.ncols(),
        });
    }
    let m = v.nrows();
    if m < k {
        return Err(Error::DimensionMismatch {
            context: "apply_block_householder v.nrows must be >= v.ncols".to_owned(),
            expected: k,
            actual: m,
        });
    }
    if c.nrows() != m {
        return Err(Error::DimensionMismatch {
            context: "apply_block_householder c.nrows".to_owned(),
            expected: m,
            actual: c.nrows(),
        });
    }
    let n = c.ncols();
    if k == 0 || n == 0 {
        return Ok(());
    }

    let total_bytes = apply_storage(m, k, n, par)?;
    // Each trailing column is independent. Keep both GEMMs and all
    // triangular products for a group on one worker, in the same order.
    #[cfg(feature = "rayon")]
    if transpose_t && k >= 16 && c.is_col_major() && n >= 96 && m.saturating_mul(n) >= 16_384 {
        let workers = par.partition_budget().min(MAX_WY_SLABS).min(n / 48);
        if workers > 1 {
            let bytes = apply_storage(m, k, n.div_ceil(workers), Par::Seq)?;
            // Preserve the public scratch bound, including on small GEMMs.
            if bytes <= total_bytes / workers {
                let frame = ws.try_scope(bytes * workers)?;
                return apply_parallel(v, t, c, par, frame, workers, bytes);
            }
        }
    }
    apply_columns(v, t, c, transpose_t, par, ws.try_scope(total_bytes)?)
}

#[cfg(feature = "rayon")]
const MAX_WY_SLABS: usize = 16;

#[cfg(feature = "rayon")]
fn apply_parallel(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
    workers: usize,
    bytes: usize,
) -> Result<()> {
    use std::sync::Mutex;
    let n = c.ncols();
    let mut jobs: [Mutex<Option<_>>; MAX_WY_SLABS] = [const { Mutex::new(None) }; MAX_WY_SLABS];
    for (idx, job) in jobs.iter_mut().enumerate().take(workers) {
        let width = n / workers + usize::from(idx < n % workers);
        let (block, rest) = c.split_at_col_mut(width)?;
        let (scratch, tail) = frame.try_split_bytes(bytes)?;
        c = rest;
        frame = tail;
        *job.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((block, scratch));
    }
    let error = Mutex::new(Ok(()));
    linearspan_core::execute_chunks(par, workers, 1, |start, end| {
        for job in &jobs[start..end] {
            if let Some((block, scratch)) = job.lock().unwrap_or_else(|e| e.into_inner()).take()
                && let Err(e) = apply_columns(v, t, block, true, Par::Seq, scratch)
            {
                *error.lock().unwrap_or_else(|e| e.into_inner()) = Err(e);
            }
        }
    });
    error.into_inner().unwrap_or_else(|e| e.into_inner())
}

fn apply_columns(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    transpose_t: bool,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let k = t.nrows();
    let n = c.ncols();
    let tail_rows = v.nrows() - k;
    let w_elems = k * n; // Checked by apply_storage for the full matrix.
    let (w, frame) = frame.try_alloc::<f64>(w_elems)?;
    let (packed, mut rest_frame) = frame.try_alloc::<f64>(w_elems)?;

    // Row-major W lets AXPY process independent right-hand sides together.
    transpose_tile_col_to_row(
        c.as_ref().subrows(0, k)?,
        MatMut::from_row_major_slice_mut(w, k, n)?,
    )?;
    with_fma(
        #[inline(always)]
        || {
            // W <- V1^T C1. Later rows still hold C1 when updating row r.
            for r in 0..k {
                let (head, tail) = w.split_at_mut((r + 1) * n);
                let dst = &mut head[r * n..];
                wy_rows(dst, tail, |i| v[(r + 1 + i, r)]);
            }
        },
    );

    // Keep the first GEMM's destination column-major. Reinterpret W as its
    // column-major transpose for the tiled layout conversion.
    if tail_rows > 0 {
        transpose_tile_col_to_row(
            MatRef::from_col_major_slice(w, n, k)?,
            MatMut::from_row_major_slice_mut(packed, n, k)?,
        )?;
        gemm_dispatch_with_frame(
            1.0,
            MatMut::from_col_major_slice_mut(packed, k, n)?,
            1.0,
            v.subrows(k, tail_rows)?.transpose(),
            c.as_ref().subrows(k, tail_rows)?,
            par,
            rest_frame.reborrow(),
        )?;
        transpose_tile_col_to_row(
            MatRef::from_col_major_slice(packed, k, n)?,
            MatMut::from_row_major_slice_mut(w, k, n)?,
        )?;
    }

    // Reuse the packing buffer for the row accumulator. Visit output rows in
    // dependency order, always accumulating products in increasing p order.
    let tmp = &mut packed[..n];
    with_fma(
        #[inline(always)]
        || {
            for step in 0..k {
                let r = if transpose_t { k - 1 - step } else { step };
                tmp.fill(0.0);
                if transpose_t {
                    wy_rows(tmp, &w[..(r + 1) * n], |p| t[(p, r)]);
                } else {
                    wy_rows(tmp, &w[r * n..], |p| t[(r, r + p)]);
                }
                w[r * n..(r + 1) * n].copy_from_slice(tmp);
            }
        },
    );

    // C2 <- C2 - V2 W before overwriting W with V1 W.
    if tail_rows > 0 {
        let v2 = v.subrows(k, tail_rows)?;
        let w_ref = MatRef::from_row_major_slice(w, k, n)?;
        let c2_mut = c.reborrow_mut().subrows_mut(k, tail_rows)?;
        gemm_dispatch_with_frame(1.0, c2_mut, -1.0, v2, w_ref, par, rest_frame.reborrow())?;
    }

    with_fma(
        #[inline(always)]
        || {
            for r in (0..k).rev() {
                let (head, tail) = w.split_at_mut(r * n);
                let dst = &mut tail[..n];
                wy_rows(dst, head, |p| v[(r, p)]);
            }
        },
    );

    if c.is_col_major() {
        transpose_tile_col_to_row(
            MatRef::from_col_major_slice(w, n, k)?,
            MatMut::from_row_major_slice_mut(packed, n, k)?,
        )?;
        for (j, src) in packed.chunks_exact(k).enumerate() {
            let dst = c
                .col_slice_mut(0, j, k)
                .ok_or_else(|| Error::InvalidInput {
                    detail: "compact-WY column is not contiguous".to_owned(),
                })?;
            for (out, &sum) in dst.iter_mut().zip(src) {
                *out -= sum;
            }
        }
    } else {
        for (r, src) in w.chunks_exact(n).enumerate() {
            for (j, &sum) in src.iter().enumerate() {
                c[(r, j)] -= sum;
            }
        }
    }

    Ok(())
}

/// Apply the compact-WY block Householder reflector from the left:
/// $C \leftarrow Q C = (I - V T V^\top) C$ in place using BLAS-3 GEMM and a reusable
/// [`Workspace`] (`0` heap allocations after warm-up).
///
/// Treats `v` ($m \times k$, $m \ge k$) as unit lower trapezoidal and reads only the upper
/// triangle of `t` ($k \times k$).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if matrix shapes are incompatible, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn apply_block_householder_left_in_place<'exec>(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    c: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into()
        .run(|par| apply_block_householder_left_impl(v, t, c, false, par, ws))
}

/// Apply the transposed compact-WY block Householder reflector from the left:
/// $C \leftarrow Q^\top C = (I - V T^\top V^\top) C$ in place using BLAS-3 GEMM and a reusable
/// [`Workspace`] (`0` heap allocations after warm-up).
///
/// Treats `v` ($m \times k$, $m \ge k$) as unit lower trapezoidal and reads only the upper
/// triangle of `t` ($k \times k$).
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if matrix shapes are incompatible, or
/// [`Error::AllocationFailed`] if workspace growth fails.
pub fn apply_block_householder_transpose_left_in_place<'exec>(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    c: MatMut<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into()
        .run(|par| apply_block_householder_left_impl(v, t, c, true, par, ws))
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, Par, Workspace, l2_norm};

    use super::{
        apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
        block_householder_workspace_bytes, build_block_householder_t, householder_reflector,
    };

    fn apply_single_reflector(v: &[f64], tau: f64, col: &mut [f64]) {
        if tau == 0.0 {
            return;
        }
        let mut dot = 0.0_f64;
        for (&vi, &ci) in v.iter().zip(col.iter()) {
            dot = vi.mul_add(ci, dot);
        }
        let factor = tau * dot;
        for (&vi, ci) in v.iter().zip(col.iter_mut()) {
            *ci -= factor * vi;
        }
    }

    #[test]
    fn householder_reflector_handles_standard_zero_tail_and_extreme_scales() {
        assert_eq!(householder_reflector(&mut []), (0.0, 0.0));
        let mut single = [-4.5];
        assert_eq!(householder_reflector(&mut single), (-4.5, 0.0));
        assert_eq!(single, [1.0]);

        // Zero tail => tau = 0.0.
        let mut ztail = [7.25, 0.0, -0.0, 0.0];
        let (beta, tau) = householder_reflector(&mut ztail);
        assert_eq!(beta, 7.25);
        assert_eq!(tau, 0.0);
        assert_eq!(ztail[0], 1.0);

        // Standard & negative leading element.
        for orig in [
            vec![3.0, 4.0, 12.0],
            vec![-3.0, 4.0, -12.0],
            vec![0.0, 3.0, -4.0],
            vec![-0.0, 3.0, 4.0],
        ] {
            let mut v = orig.clone();
            let (beta, tau) = householder_reflector(&mut v);
            assert_eq!(v[0], 1.0);
            assert!((1.0..=2.0).contains(&tau));
            let mut y = orig.clone();
            apply_single_reflector(&v, tau, &mut y);
            assert!((y[0] - beta).abs() <= 1e-13 * beta.abs().max(1.0));
            for &yi in &y[1..] {
                assert!(yi.abs() <= 1e-13 * beta.abs().max(1.0));
            }
            // Verify H^2 x == x (involution / orthogonality).
            apply_single_reflector(&v, tau, &mut y);
            for (yi, oi) in y.iter().zip(&orig) {
                assert!((yi - oi).abs() <= 1e-13 * beta.abs().max(1.0));
            }
        }

        // Extreme scales: 1e-300, deep subnormals, and 1e300.
        for scale in [1e-300_f64, 1e-200, 1e200, 1e300] {
            let orig = [3.0 * scale, -4.0 * scale, 12.0 * scale];
            let mut v = orig;
            let (beta, tau) = householder_reflector(&mut v);
            assert!(beta.is_finite() && tau.is_finite());
            assert_eq!(v[0], 1.0);
            assert!((beta / (-13.0 * scale) - 1.0).abs() <= 1e-14);
            let mut y = orig;
            apply_single_reflector(&v, tau, &mut y);
            assert!((y[0] / beta - 1.0).abs() <= 1e-14);
            assert!(y[1].abs() <= 1e-14 * 13.0 * scale);
            assert!(y[2].abs() <= 1e-14 * 13.0 * scale);
        }

        // Deep subnormal exactness: [3 * min_sub, 4 * min_sub] -> beta = -5 * min_sub.
        let mut sub = [f64::from_bits(3), f64::from_bits(4)];
        let (beta_sub, tau_sub) = householder_reflector(&mut sub);
        assert_eq!(beta_sub, -f64::from_bits(5));
        assert!((tau_sub - 1.6).abs() <= 1e-15);
        // Wide dynamic range above HI_THRESH must downscale by exact_pow2_scale(scale_probe)
        // instead of fixed 2^-600, preserving tiny tails without underflow or mantissa loss.
        for (tail_exp, want_exp) in [(-500_i32, -902_i32), (-450, -852)] {
            let orig = [super::pow2_f64(401), 1.5 * super::pow2_f64(tail_exp)];
            let mut v = orig;
            let (beta, tau) = householder_reflector(&mut v);
            let want_v1 = 1.5 * super::pow2_f64(want_exp);
            assert_eq!(beta, -orig[0]);
            assert_eq!(tau, 2.0);
            assert_eq!(v[0], 1.0);
            assert!(
                (v[1] / want_v1 - 1.0).abs() <= 2.0 * f64::EPSILON,
                "tail_exp={tail_exp}: got {:e}, want {:e}",
                v[1],
                want_v1
            );
            let mut y = orig;
            apply_single_reflector(&v, tau, &mut y);
            assert_eq!(y[0], beta);
            assert!(y[1].abs() <= 2.0 * f64::EPSILON * orig[1]);
        }
    }

    #[test]
    fn reflector_norm_probe_handles_thresholds_and_nonfinite_tails() {
        // The norm can cross a threshold even when the maximum entry does not.
        for exp in [-403, -402, -401, 397, 398, 399] {
            let scale = super::pow2_f64(exp);
            let mut x = [-3.0 * scale, 4.0 * scale];
            let (beta, tau) = householder_reflector(&mut x);
            assert_eq!(beta, 5.0 * scale);
            assert_eq!(tau, 1.6);
            assert_eq!(x, [1.0, -0.5]);
        }
        let mut x = [f64::MAX, f64::MAX];
        let (beta, tau) = householder_reflector(&mut x);
        assert_eq!(beta, f64::NEG_INFINITY);
        assert!(tau.is_finite() && x[1].is_finite());

        let mut x = [-1.0, 2.0, f64::INFINITY, f64::NAN];
        let (beta, tau) = householder_reflector(&mut x);
        assert!(beta.is_nan() && tau.is_nan());
        let (beta, tau) = householder_reflector(&mut x[..3]);
        assert_eq!(beta, f64::NEG_INFINITY);
        assert!(tau.is_nan());
    }

    #[test]
    fn wy_sizing_checks_invalid_shapes_overflow_and_build_only() {
        let size = |m, k, n| block_householder_workspace_bytes(m, k, n, Par::Seq);
        assert_eq!(size(usize::MAX, 0, usize::MAX).unwrap(), 0);
        assert!(matches!(
            size(3, 4, 1),
            Err(Error::DimensionMismatch { .. })
        ));
        for dims in [
            (usize::MAX, 1, 0),
            (3, 2, usize::MAX),
            (1, 1, usize::MAX / 8),
        ] {
            assert!(matches!(
                size(dims.0, dims.1, dims.2),
                Err(Error::AllocationFailed { .. })
            ));
        }
        let v = Mat::from_fn_row_major(113, 4, |i, j| (i + j) as f64 / 128.0);
        let mut ws = Workspace::with_capacity_bytes(size(113, 4, 0).unwrap()).unwrap();
        let cap = ws.capacity_bytes();
        let mut t = Mat::zeros(4, 4);
        build_block_householder_t(v.as_ref(), &[0.5; 4], t.as_mut(), &mut ws).unwrap();
        assert_eq!(ws.capacity_bytes(), cap);
        assert!(t[(0, 3)].is_finite());
    }

    #[test]
    fn wy_column_prefixes_match_rowwise_fmas_in_padded_output() {
        let (m, k) = (37, 13);
        let v = Mat::from_fn(m, k, |i, j| {
            if i <= j {
                f64::NAN
            } else {
                (((17 * i + j * 11) % 19) as f64 - 9.) / 128.
            }
        });
        let taus: Vec<_> = (0..k).map(|j| if j % 5 == 3 { 0. } else { 1.25 }).collect();
        let mut row = Mat::zeros_row_major(k, k);
        let mut col = Mat::from_fn(k + 2, k, |_, _| f64::NAN);
        let mut ws = Workspace::new();
        build_block_householder_t(v.as_ref(), &taus, row.as_mut(), &mut ws).unwrap();
        build_block_householder_t(
            v.as_ref(),
            &taus,
            col.as_mut().submatrix_mut(1, 0, k, k).unwrap(),
            &mut ws,
        )
        .unwrap();
        for j in 0..k {
            assert!(col[(0, j)].is_nan() && col[(k + 1, j)].is_nan());
            for i in 0..k {
                assert!(row[(i, j)].is_finite());
                assert_eq!(row[(i, j)].to_bits(), col[(i + 1, j)].to_bits());
            }
        }
    }

    #[test]
    fn compact_wy_matches_sequential_householder_for_both_q_and_qt_and_ignores_upper_r() {
        let (m, k, n) = (19, 6, 11);
        let bytes = block_householder_workspace_bytes(m, k, n, Par::Seq).unwrap();
        let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
        let cap = ws.capacity_bytes();
        // Exact binary fractions avoid platform-dependent transcendental rounding.
        // The leading square block is strictly diagonally dominant, hence full rank.
        let mut a_panel = Mat::from_fn(m, k, |i, j| {
            let code = (17 * i + 23 * j + 11 * i * j + 7) % 31;
            let offset = (code as f64 - 15.0) / 128.0;
            if i == j { 1.0 + offset } else { offset }
        });
        let mut taus = vec![0.0_f64; k];
        let mut seq_vs: Vec<Vec<f64>> = Vec::with_capacity(k);

        // Panel QR factorization storing R on/above diagonal and essential V below diagonal.
        for j in 0..k {
            // Make column 3 have zero tail to test tau == 0.0 inside a WY block!
            if j == 3 {
                for i in (j + 1)..m {
                    a_panel[(i, j)] = 0.0;
                }
            }
            let mut col_vec: Vec<f64> = (j..m).map(|i| a_panel[(i, j)]).collect();
            let (beta, tau) = householder_reflector(&mut col_vec);
            taus[j] = tau;
            // Store R[j, j] = beta on diagonal (NOT 1.0!) to prove implicit unit diagonal works.
            a_panel[(j, j)] = beta;
            for i in (j + 1)..m {
                a_panel[(i, j)] = col_vec[i - j];
            }
            // Update remaining panel columns j+1..k by H_j.
            for col_idx in (j + 1)..k {
                let mut rhs: Vec<f64> = (j..m).map(|i| a_panel[(i, col_idx)]).collect();
                apply_single_reflector(&col_vec, tau, &mut rhs);
                for i in j..m {
                    a_panel[(i, col_idx)] = rhs[i - j];
                }
            }
            seq_vs.push(col_vec);
        }

        // Poison diagonal & strict upper triangle of V with NaN to prove WY never reads them!
        let mut v_poisoned = a_panel.clone();
        for j in 0..k {
            for i in 0..=j {
                v_poisoned[(i, j)] = f64::NAN;
            }
        }
        let v_rm = v_poisoned.to_row_major();

        let mut t_cm = Mat::from_fn(k, k, |_, _| f64::NAN);
        let mut t_rm = Mat::from_fn_row_major(k, k, |_, _| f64::NAN);
        build_block_householder_t(v_poisoned.as_ref(), &taus, t_cm.as_mut(), &mut ws).unwrap();
        build_block_householder_t(v_rm.as_ref(), &taus, t_rm.as_mut(), &mut ws).unwrap();
        for i in 0..k {
            for j in 0..k {
                assert!((t_cm[(i, j)] - t_rm[(i, j)]).abs() <= 1e-14);
                if i > j {
                    assert_eq!(t_cm[(i, j)], 0.0);
                }
            }
        }

        let c_orig = Mat::from_fn(m, n, |i, j| ((i * 3 + j * 11) as f64) * 0.2 - 1.3);

        // Reference sequential Q * C = H_0 H_1 ... H_{k-1} C.
        let mut c_q_seq = c_orig.clone();
        for j in (0..k).rev() {
            for col_idx in 0..n {
                let mut slice: Vec<f64> = (j..m).map(|i| c_q_seq[(i, col_idx)]).collect();
                apply_single_reflector(&seq_vs[j], taus[j], &mut slice);
                for i in j..m {
                    c_q_seq[(i, col_idx)] = slice[i - j];
                }
            }
        }

        // Reference sequential Q^T * C = H_{k-1} ... H_1 H_0 C.
        let mut c_qt_seq = c_orig.clone();
        for j in 0..k {
            for col_idx in 0..n {
                let mut slice: Vec<f64> = (j..m).map(|i| c_qt_seq[(i, col_idx)]).collect();
                apply_single_reflector(&seq_vs[j], taus[j], &mut slice);
                for i in j..m {
                    c_qt_seq[(i, col_idx)] = slice[i - j];
                }
            }
        }

        // Test WY apply on both ColMajor and RowMajor C (and verify Q^T (Q C) == C!).
        for row_major in [false, true] {
            let mut c_q_wy = if row_major {
                c_orig.to_row_major()
            } else {
                c_orig.clone()
            };
            let mut c_qt_wy = c_q_wy.clone();

            apply_block_householder_left_in_place(
                v_poisoned.as_ref(),
                t_cm.as_ref(),
                c_q_wy.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            apply_block_householder_transpose_left_in_place(
                v_rm.as_ref(),
                t_rm.as_ref(),
                c_qt_wy.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            assert_eq!(ws.capacity_bytes(), cap);
            let mut q_err_sq = 0.0_f64;
            let mut qt_err_sq = 0.0_f64;
            let mut c_norm_sq = 0.0_f64;
            for i in 0..m {
                for j in 0..n {
                    let dq = (c_q_wy[(i, j)] - c_q_seq[(i, j)]).abs();
                    let dqt = (c_qt_wy[(i, j)] - c_qt_seq[(i, j)]).abs();
                    let scale_q = c_q_seq[(i, j)].abs().max(1.0);
                    let scale_qt = c_qt_seq[(i, j)].abs().max(1.0);
                    assert!(
                        dq <= 1e-14 * scale_q,
                        "Q mismatch at ({i}, {j}) row_major={row_major}: wy={} seq={} diff={dq:e}",
                        c_q_wy[(i, j)],
                        c_q_seq[(i, j)]
                    );
                    assert!(
                        dqt <= 1e-14 * scale_qt,
                        "Q^T mismatch at ({i}, {j}) row_major={row_major}: wy={} seq={} diff={dqt:e}",
                        c_qt_wy[(i, j)],
                        c_qt_seq[(i, j)]
                    );
                    q_err_sq += dq * dq;
                    qt_err_sq += dqt * dqt;
                    c_norm_sq += c_orig[(i, j)] * c_orig[(i, j)];
                }
            }
            assert!(q_err_sq.sqrt() / c_norm_sq.sqrt() <= 1e-14);
            assert!(qt_err_sq.sqrt() / c_norm_sq.sqrt() <= 1e-14);

            // Roundtrip Q^T (Q C) == C confirms orthogonality.
            apply_block_householder_transpose_left_in_place(
                v_poisoned.as_ref(),
                t_cm.as_ref(),
                c_q_wy.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let c_q_ref = c_q_wy.as_ref();
            let c_orig_ref = c_orig.as_ref();
            let err: Vec<f64> = (0..m)
                .flat_map(|i| (0..n).map(move |j| c_q_ref[(i, j)] - c_orig_ref[(i, j)]))
                .collect();
            assert!(l2_norm(&err) <= 1e-14 * m as f64);
        }

        // Invalid shapes.
        let mut t_bad = Mat::<f64>::zeros(k, k + 1);
        assert!(matches!(
            build_block_householder_t(v_poisoned.as_ref(), &taus, t_bad.as_mut(), &mut ws),
            Err(Error::DimensionMismatch { .. })
        ));
        let mut c_bad = Mat::<f64>::zeros(m - 1, n);
        assert!(matches!(
            apply_block_householder_left_in_place(
                v_poisoned.as_ref(),
                t_cm.as_ref(),
                c_bad.as_mut(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    #[cfg(not(miri))]
    fn parallel_wy_has_identical_bits_and_fits_the_workspace_bound() {
        let (m, k, n) = (385, 31, 199);
        let v = Mat::from_fn(m, k, |i, j| {
            if i <= j {
                f64::NAN
            } else {
                ((i + j) % 41) as f64 / 4096.
            }
        });
        let t = Mat::from_fn(k, k, |i, j| {
            if i > j {
                f64::NAN
            } else {
                ((i + j) % 73) as f64 / 128.
            }
        });
        let input = Mat::from_fn(m + 2, n, |i, j| {
            [1e300, 1e-305, -0.0, 1.0][j % 4] * ((i + j) % 37) as f64
        });
        let mut reference = input.clone();
        for par in [Par::Seq, Par::Threads(3), Par::Threads(4)] {
            let bytes = block_householder_workspace_bytes(m, k, n, par).unwrap();
            let mut ws = Workspace::with_capacity_bytes(bytes).unwrap();
            let mut output = input.clone();
            apply_block_householder_transpose_left_in_place(
                v.as_ref(),
                t.as_ref(),
                output.as_mut().subrows_mut(1, m).unwrap(),
                par,
                &mut ws,
            )
            .unwrap();
            assert_eq!(ws.capacity_bytes(), bytes);
            if par == Par::Seq {
                reference = output;
            } else {
                for j in 0..n {
                    for i in 0..m + 2 {
                        assert_eq!(output[(i, j)].to_bits(), reference[(i, j)].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn square_wy_preserves_fma_order_on_strided_rhs() {
        use linearspan_core::MatMut;
        const K: usize = 11;
        let k = K;
        let v = Mat::from_fn(k, k, |r, p| {
            if r <= p {
                f64::NAN
            } else {
                (r as f64 - 2.0 * p as f64) / 7.0
            }
        });
        let t = Mat::from_fn(k, k, |r, p| {
            if r > p {
                f64::NAN
            } else {
                (r + p + 1) as f64 / 9.0
            }
        });
        let mut ws = Workspace::new();
        for n in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
            for transpose in [false, true] {
                let stride = 2 * k + 1;
                let mut storage = vec![42.0; stride * n];
                let mut c = MatMut::from_strided_slice_mut(&mut storage, k, n, 2, stride).unwrap();
                let input = Mat::from_fn(k, n, |i, j| {
                    [1e300, 1e-305, -0.0, 1.0][j % 4] * (i as f64 - 2.0)
                });
                c.copy_from(input.as_ref()).unwrap();
                super::apply_block_householder_left_impl(
                    v.as_ref(),
                    t.as_ref(),
                    c.reborrow_mut(),
                    transpose,
                    Par::Seq,
                    &mut ws,
                )
                .unwrap();
                for j in 0..n {
                    let mut w = [0.0; K];
                    let mut y = [0.0; K];
                    for r in 0..k {
                        w[r] = (r + 1..k).fold(input[(r, j)], |sum, p| {
                            v[(p, r)].mul_add(input[(p, j)], sum)
                        });
                    }
                    for r in 0..k {
                        y[r] = if transpose {
                            (0..=r).fold(0.0, |sum, p| t[(p, r)].mul_add(w[p], sum))
                        } else {
                            (r..k).fold(0.0, |sum, p| t[(r, p)].mul_add(w[p], sum))
                        };
                        let update = (0..r).fold(y[r], |sum, p| v[(r, p)].mul_add(y[p], sum));
                        assert_eq!(c[(r, j)].to_bits(), (input[(r, j)] - update).to_bits());
                    }
                }
                for col in storage.chunks_exact(stride) {
                    assert!(col.iter().skip(1).step_by(2).all(|&v| v == 42.0));
                }
            }
        }
    }
}
