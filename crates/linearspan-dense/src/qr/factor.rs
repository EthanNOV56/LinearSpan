//! Blocked BLAS-3 compact-WY unpivoted fast path, Drmač–Bujanović column-pivoted Householder QR,
//! and exact power-of-two column equilibration for [`ColPivQr`].

use linearspan_blas::blas1::with_fma;
use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
use linearspan_blas::{
    apply_block_householder_transpose_left_in_place, blas2::gemv_panel_into,
    block_householder_workspace_bytes, build_block_householder_t, householder_reflector,
};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Par, Result, Workspace, l2_norm, validate_finite_mat_named,
    validate_non_empty_mat,
};

use super::compact::{self, peak, separated_columns};
use super::panel_wy::{
    DIRECT_WY_MAX_NRHS, DirectApplyStatus, apply_block_direct_col_major,
    apply_householder_cols_fma, factor_panel_and_t_col_major,
};
use super::{ColPivQr, ColPivQrBuffer, Design, QR_NB, default_rel_tol};
use crate::reuse::{resize, resize_mat};
use crate::{centered_spectrum_shift, exceeds_rel_threshold, ilog2_floor_pos, scale_by_pow2_exp};

/// Exponent threshold outside which un-equilibrated [`ColPivQr::factor`] applies an exact uniform
/// global power-of-two pre-shift so near-`f64::MAX` (`1e308`) and subnormal (`f64::from_bits(1)`)
/// matrices never overflow Euclidean norms or underflow BLAS-2/3 inner products.
const GLOBAL_SHIFT_EXP_THRESH: i32 = 450;

/// Minimum relative diagonal conditioning ratio required to accept the blocked unpivoted fast path.
const BLOCKED_FAST_MIN_RATIO: f64 = 1e-8;
// The short range check in compact::unshifted implies this test.
const _: () = assert!(crate::pow2_f64(-27) > 0.5 * BLOCKED_FAST_MIN_RATIO);

// Maximum panel width for blocked `dgeqp3` (`F`-panel BLAS-3 GEMM).
const PIV_NB: usize = 32;

/// Smooth adaptive `dgeqp3` panel width: keeps L3-write-saving BLAS-3 GEMM active on tall-skinny
/// panels (`50kx20` -> `nb = 8`) and moderate square matrices (`N=128` -> `nb = 16`) while using
/// `nb = 32` for large panels (`N > 192`).
#[inline]
const fn piv_nb(m: usize, p: usize) -> usize {
    if m.saturating_mul(p) >= 32_768 && p >= 12 {
        if p <= 32 {
            8
        } else if p <= 96 {
            16
        } else {
            PIV_NB
        }
    } else {
        let k = if m < p { m } else { p };
        if k <= 192 { 16 } else { PIV_NB }
    }
}

fn pivot_storage(m: usize, p: usize, par: Par) -> Result<(usize, usize)> {
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let norms = Workspace::bytes_for::<f64>(p)?
        .checked_mul(2)
        .ok_or_else(overflow)?;
    let nb = piv_nb(m, p);
    let min_block = if nb < 16 { nb } else { 16 };
    if m.min(p) < min_block {
        return Ok((0, norms));
    }
    // F is p by nb with one extra p-vector for the exposed R row.
    // A cancelled downdate may end the panel at any width up to nb.
    let len = p.checked_mul(nb + 1).ok_or_else(overflow)?;
    let gemm = gemm_workspace_bytes(m, p, nb, par)?;
    let total = Workspace::bytes_for::<f64>(len)?
        .checked_add(norms)
        .and_then(|bytes| bytes.checked_add(gemm))
        .ok_or_else(overflow)?;
    Ok((len, total))
}

// Maximum column count for the unblocked Level-2 panel path on small/moderate matrices.
// For tall matrices exceeding L2 slice (`m * p >= 32_768`), cap at `8` so `50kx20` uses `nb = 8`
// compact-WY with Pythagorean early abort instead of sweeping all `20` columns unblocked.
#[cfg(not(miri))]
const DIRECT_PANEL_MAX: usize = 24;
#[cfg(miri)]
const DIRECT_PANEL_MAX: usize = 16;

// Narrow compact-WY block width for moderate column counts (`p <= 80`), matching two 8-wide SIMD
// microkernel strips so trailing updates stay BLAS-3 dominated while keeping `T` builds small.
#[cfg(not(miri))]
const SMALL_WY_NB: usize = 16;
#[cfg(miri)]
const SMALL_WY_NB: usize = 8;

#[inline]
fn use_direct_panel(m: usize, p: usize) -> bool {
    let cap = if m.saturating_mul(p) >= 32_768 {
        8
    } else {
        DIRECT_PANEL_MAX
    };
    compact::short(m, p) || p <= cap
}

// Building T costs O(m k nb) in repeated column scans, while trailing BLAS-3 updates amortize
// packing over nb columns (optimal nb scales as O(sqrt(p)) quantized to 8-wide SIMD strips).
// Keep lazy T narrow (8) for single tall direct panels with long columns (>= 32 KiB per column).
// Store the chosen width in T.nrows().
fn wy_width(m: usize, p: usize) -> usize {
    let k = m.min(p);
    let cap = if k <= DIRECT_PANEL_MAX && m >= 4_096 {
        8
    } else if k <= 80 {
        SMALL_WY_NB
    } else if k <= 6 * QR_NB {
        QR_NB / 2
    } else {
        QR_NB
    };
    cap.min(k)
}

// Packing the transposed views converts row to column storage in tiles.
fn copy_design(src: MatRef<'_, f64>, mut dst: MatMut<'_, f64>) -> Result<()> {
    if src.is_row_major() && !src.is_col_major() {
        linearspan_blas::transpose_tile_col_to_row(src.transpose(), dst.transpose_mut())
    } else {
        dst.copy_from(src)
    }
}

// Pivot workspace, the separation screen and the WY build/apply phases never overlap.
// Each WY build uses at most p doubles for a column-major panel.
fn prepare_workspace(m: usize, p: usize, par: Par, ws: &mut Workspace) -> Result<()> {
    let (_, mut bytes) = pivot_storage(m, p, par)?;
    if m >= p && !use_direct_panel(m, p) {
        let nb = wy_width(m, p);
        for end in (nb..p).step_by(nb) {
            bytes = bytes.max(block_householder_workspace_bytes(
                m - (end - nb),
                nb,
                p - end,
                par,
            )?);
        }
    }
    ws.preallocate(bytes)
}

/// Validate a non-negative finite relative tolerance parameter.
#[inline]
fn validate_rel_tol(name: &str, tol_rel: f64) -> Result<()> {
    if !tol_rel.is_finite() {
        return Err(Error::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if tol_rel < 0.0 {
        return Err(Error::InvalidInput {
            detail: format!("`{name}` must be non-negative, got {tol_rel}"),
        });
    }
    Ok(())
}

// A worker owns both its matrix columns and the matching coefficient slice.
// Outputs are independent. Only the caller makes pivot decisions.
fn column_jobs<'a>(
    par: Par,
    mut matrix: MatMut<'a, f64>,
    mut coefficients: &'a mut [f64],
    run: impl Fn(MatMut<'a, f64>, &'a mut [f64]) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    const MAX: usize = 16;
    let n = matrix.ncols();
    let work = matrix.nrows().saturating_mul(n);
    let workers = if work < 65_536 {
        1
    } else {
        par.partition_budget().min(MAX).min(n / 2)
    };
    if workers <= 1 {
        return run(matrix, coefficients);
    }
    // Each job owns complete columns, so workers may take another
    // group without changing any dot product or pivot reduction.
    // Keep at least 32 columns and 32 Ki elements per extra job.
    let parts = (workers * 4)
        .min(MAX)
        .min(n / 32)
        .min(work / 32_768)
        .max(workers);
    let mut jobs: [Mutex<Option<_>>; MAX] = [const { Mutex::new(None) }; MAX];
    for (idx, item) in jobs.iter_mut().enumerate().take(parts) {
        let len = n / parts + usize::from(idx < n % parts);
        let (block, rest) = matrix.split_at_col_mut(len)?;
        matrix = rest;
        let (c, d) = coefficients.split_at_mut(if coefficients.is_empty() { 0 } else { len });
        coefficients = d;
        *item.get_mut().unwrap_or_else(|e| e.into_inner()) = Some((block, c));
    }
    let err = Mutex::new(Ok(()));
    let cursor = AtomicUsize::new(0);
    linearspan_core::execute_chunks(par, workers, 1, |_, _| {
        while let Some(item) = jobs[..parts].get(cursor.fetch_add(1, Ordering::Relaxed)) {
            if let Some((block, c)) = item.lock().unwrap_or_else(|e| e.into_inner()).take()
                && let Err(e) = run(block, c)
            {
                *err.lock().unwrap_or_else(|e| e.into_inner()) = Err(e);
            }
        }
    });
    err.into_inner().unwrap_or_else(|e| e.into_inner())
}

// Apply `H = I - tau * [1; v_tail] * [1; v_tail]^T` via hoisted `with_fma` 4-column kernel
// (`0` `ger_into` finiteness re-scans, `0`-ULP identical across `Par::Seq` and `Par::Threads`).
fn update_columns(
    tau: f64,
    v_tail: &[f64],
    right: MatMut<'_, f64>,
    j: usize,
    par: Par,
) -> Result<()> {
    column_jobs(par, right, &mut [], |right, _| {
        apply_householder_cols_fma(tau, v_tail, right, j)
    })
}

/// The owned QR copy has unit row stride even when a later panel skips earlier rows.
pub(super) fn factor_unpivoted_panel_col_major(
    panel: MatMut<'_, f64>,
    taus: &mut [f64],
    min_diag: &mut f64,
    max_diag: &mut f64,
    fast_ratio: f64,
    _par: Par,
) -> Result<bool> {
    factor_panel_and_t_col_major(panel, taus, None, Some((min_diag, max_diag, fast_ratio)))
}

/// Populate compact-WY block factors `t_factors[0..kb, b0..b0+kb]` across all blocks of `0..k`.
fn build_all_compact_wy_blocks(
    qr: MatRef<'_, f64>,
    taus: &[f64],
    mut t_factors: MatMut<'_, f64>,
    ws: &mut Workspace,
) -> Result<()> {
    let m = qr.nrows();
    let k = taus.len();
    let mut b0 = 0_usize;
    while b0 < k {
        let kb = (k - b0).min(t_factors.nrows());
        let v_blk = qr.submatrix(b0, b0, m - b0, kb)?;
        let t_blk = t_factors.reborrow_mut().submatrix_mut(0, b0, kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b0 + kb], t_blk, ws)?;
        b0 += kb;
    }
    Ok(())
}

/// Scale a finite design, returning its inverse shift and whether the
/// unpivoted diagonal screen is still feasible. None means all zeros.
pub(crate) fn scale_design(qr: &mut Mat<f64>) -> Result<Option<(i32, bool)>> {
    let m = qr.nrows();
    let flat = qr
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal QR copy is not column-major".to_owned(),
        })?;
    let first = peak(&flat[..m]);
    let mut hi = first;
    let mut lo = first;
    for col in flat[m..].chunks_exact(m) {
        let peak = peak(col);
        lo = lo.min(peak);
        hi = hi.max(peak);
    }
    if hi == 0. {
        return Ok(None);
    }
    // The first diagonal has magnitude ||a_0||₂ and every diagonal
    // is bounded by ||a_j||₂. Hence min |Rjj| ≤ sqrt(m) lo, while
    // max |Rjj| ≥ first. Leave a factor of two for rounding. When
    // first is zero, a zero first diagonal already fails the screen.
    // A failed bound only selects CPQR, it never determines rank.
    let attempt = lo * (m as f64).sqrt() > (0.5 * BLOCKED_FAST_MIN_RATIO) * first;
    let high = ilog2_floor_pos(hi);
    if (-GLOBAL_SHIFT_EXP_THRESH..=GLOBAL_SHIFT_EXP_THRESH).contains(&high) {
        return Ok(Some((0, attempt)));
    }
    let low = flat
        .iter()
        .filter(|&&x| x != 0.0)
        .fold(f64::INFINITY, |v, x| v.min(x.abs()));
    let low = ilog2_floor_pos(low);
    let shift = if high - low <= 1022 {
        -high
    } else {
        centered_spectrum_shift(low, high)
    };
    // The common spectral shift preserves all input significands
    // when the exponent span forces some entries to stay subnormal.
    for v in flat {
        *v = scale_by_pow2_exp(*v, shift);
    }
    Ok(Some((-shift, attempt)))
}

/// Fused single-pass `F` product (`new += F * tmp1`, `row -= F * tmp2`), write `R[j, c]`,
/// Drmač–Bujanović downdate, and next-pivot argmax inside one `with_fma` block.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Fused single-pass F-panel update + downdate + argmax eliminates two BLAS dispatches per column."
)]
fn fused_f_update_and_downdate_inner(
    f_old: &[f64],
    p: usize,
    b: usize,
    first: usize,
    j: usize,
    m: usize,
    k: usize,
    tau_nz: bool,
    tmp1: &[f64],
    tmp2: &[f64],
    row: &mut [f64],
    new: &mut [f64],
    right: &mut [f64],
    cur: &mut [f64],
    original: &[f64],
    tol3z: f64,
) -> Result<(bool, usize, f64)> {
    let rem = p - first;
    if b != 0 {
        let mut t0 = 0_usize;
        while t0 + 4 <= b {
            let f0 = &f_old[t0 * p + first..t0 * p + p];
            let f1 = &f_old[(t0 + 1) * p + first..(t0 + 1) * p + p];
            let f2 = &f_old[(t0 + 2) * p + first..(t0 + 2) * p + p];
            let f3 = &f_old[(t0 + 3) * p + first..(t0 + 3) * p + p];
            let (s0, s1, s2, s3) = (-tmp2[t0], -tmp2[t0 + 1], -tmp2[t0 + 2], -tmp2[t0 + 3]);
            if tau_nz {
                let (c0, c1, c2, c3) = (tmp1[t0], tmp1[t0 + 1], tmp1[t0 + 2], tmp1[t0 + 3]);
                for r in 0..rem {
                    let (v0, v1, v2, v3) = (f0[r], f1[r], f2[r], f3[r]);
                    new[r] = c3.mul_add(v3, c2.mul_add(v2, c1.mul_add(v1, c0.mul_add(v0, new[r]))));
                    row[r] = s3.mul_add(v3, s2.mul_add(v2, s1.mul_add(v1, s0.mul_add(v0, row[r]))));
                }
            } else {
                for r in 0..rem {
                    let (v0, v1, v2, v3) = (f0[r], f1[r], f2[r], f3[r]);
                    row[r] = s3.mul_add(v3, s2.mul_add(v2, s1.mul_add(v1, s0.mul_add(v0, row[r]))));
                }
            }
            t0 += 4;
        }
        for t in t0..b {
            let ft = &f_old[t * p + first..t * p + p];
            let st = -tmp2[t];
            if tau_nz {
                let ct = tmp1[t];
                for r in 0..rem {
                    let vt = ft[r];
                    new[r] = ct.mul_add(vt, new[r]);
                    row[r] = st.mul_add(vt, row[r]);
                }
            } else {
                for r in 0..rem {
                    row[r] = st.mul_add(ft[r], row[r]);
                }
            }
        }
    }

    let mut cancel = false;
    let mut next_piv = first;
    let mut next_max = -1.0_f64;
    for off in 0..rem {
        let c = first + off;
        let r_jc = row[off] - new[off];
        if !r_jc.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("ColPivQr produced non-finite R[{j}, {c}]"),
            });
        }
        right[off * m + j] = r_jc;
        if first < k && cur[c] != 0.0 {
            let ratio = (r_jc.abs() / cur[c]).min(1.0);
            let remaining = (1.0 - ratio) * (1.0 + ratio);
            let scale = cur[c] / original[c];
            if remaining * scale * scale <= tol3z {
                cur[c] = -1.0;
                cancel = true;
            } else {
                cur[c] *= remaining.sqrt();
            }
        }
        if cur[c] > next_max {
            next_max = cur[c];
            next_piv = c;
        }
    }
    Ok((cancel, next_piv, next_max))
}

// On entry the active matrix is A - V F^T. The exposed pivot column
// has already received its update. Store a new column
// f = tau (A^T v - F (V^T v)), expose the next R row, update Drmač–Bujanović
// column norms, and track the next pivot in a single `with_fma` pass over `F`.
#[allow(
    clippy::too_many_arguments,
    reason = "Fused expose_row + downdate + argmax avoids separate F sweeps and argmax passes."
)]
fn expose_row_and_downdate(
    par: Par,
    right: &mut [f64],
    m: usize,
    j: usize,
    k: usize,
    previous: MatRef<'_, f64>,
    tau: f64,
    v: &[f64],
    row: &mut [f64],
    work: &mut [f64],
    cur: &mut [f64],
    original: &[f64],
    tol3z: f64,
) -> Result<(bool, usize, f64)> {
    let b = previous.ncols();
    let p = row.len();
    let first = j + 1;
    let rem = p - first;
    let (old, new_full) = work.split_at_mut(p * b);
    let new = &mut new_full[first..p];
    let row_active = &mut row[first..];
    for off in 0..rem {
        row_active[off] = right[off * m + j];
    }

    let mut tmp1 = [0.0_f64; PIV_NB];
    let mut tmp2 = [0.0_f64; PIV_NB];
    if tau == 0.0 {
        new.fill(0.0);
    } else {
        let rest =
            MatMut::from_col_major_slice_mut(right, m, rem)?.submatrix_mut(j, 0, m - j, rem)?;
        column_jobs(par, rest, new, |a, out| {
            gemv_panel_into(0., out, tau, a.as_ref().transpose(), v)
        })?;
        if b != 0 {
            gemv_panel_into(0., &mut tmp1[..b], -tau, previous.transpose(), v)?;
        }
    }
    if b != 0 {
        for (t, dst) in tmp2[..b].iter_mut().enumerate() {
            *dst = previous[(0, t)];
        }
    }

    with_fma(
        #[inline(always)]
        || {
            fused_f_update_and_downdate_inner(
                old,
                p,
                b,
                first,
                j,
                m,
                k,
                tau != 0.0,
                &tmp1[..b],
                &tmp2[..b],
                row_active,
                new,
                right,
                cur,
                original,
                tol3z,
            )
        },
    )
}

/// Exponent bound strictly inside `linearspan-blas`'s `[-280, 280)` ordinary GEMM fast-path
/// window (`products::FIRST..products::END`): keeps delayed `F`-panel GEMM updates off the
/// `exact_gemm` fallback and prevents deeply cancelled subnormal roundoff noise from underflowing
/// `sum_triple_products`.
const BLOCKED_EXP_LIMIT: i32 = 240;

#[inline]
fn norms_in_blocked_range(norms: &[f64]) -> bool {
    norms.iter().all(|&x| {
        x == 0.0 || (-BLOCKED_EXP_LIMIT..=BLOCKED_EXP_LIMIT).contains(&ilog2_floor_pos(x))
    })
}

/// Column-pivoted QR shared with the thin-basis constructor. Only the basis
/// (no permutation requested) can stop at the first rejected diagonal.
/// A full QR must still form R, including all rejected directions.
pub(crate) fn factor_pivoted_columns(
    qr: &mut Mat<f64>,
    taus: &mut [f64],
    mut permutation: Option<&mut [usize]>,
    tol_rel: f64,
    par: Par,
    ws: &mut Workspace,
) -> Result<usize> {
    let (m, p) = qr.shape();
    let k = m.min(p);
    let nb = piv_nb(m, p);
    let min_block = nb.min(16);
    let (len, bytes) = pivot_storage(m, p, par)?;
    let frame = ws.try_scope(bytes)?;
    let (cur, frame) = frame.try_alloc::<f64>(p)?;
    let (original, frame) = frame.try_alloc::<f64>(p)?;
    let (work, mut frame) = frame.try_alloc::<f64>(len)?;
    let (row, f) = work.split_at_mut(p.min(len));
    column_jobs(par, qr.as_mut(), cur, |a, norms| {
        let flat = a
            .as_ref()
            .try_as_col_major_slice()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr input must have contiguous columns".to_owned(),
            })?;
        for (dst, col) in norms.iter_mut().zip(flat.chunks_exact(m)) {
            *dst = l2_norm(col);
        }
        Ok(())
    })?;
    if let Some(j) = cur.iter().position(|x| !x.is_finite()) {
        return Err(Error::NumericalInstability {
            detail: format!("ColPivQr column {j} Euclidean norm overflowed"),
        });
    }
    original.copy_from_slice(cur);
    let flat = qr
        .try_as_col_major_slice_mut()
        .ok_or_else(|| Error::InvalidInput {
            detail: "internal ColPivQr matrix is not column-major".to_owned(),
        })?;
    // Retain the direct reflector sequence for zero tolerance and wide
    // exponent ranges. A delayed product can round before cancellation.
    let mut blocked = len != 0 && tol_rel != 0.0 && norms_in_blocked_range(cur);
    let mut start = 0;
    let mut first = 0.0;
    let tol3z = f64::EPSILON.sqrt();
    let mut cached_pivot: Option<usize> = None;

    for (j, tau_slot) in taus.iter_mut().enumerate().take(k) {
        let pivot = match cached_pivot.take() {
            Some(piv) => piv,
            None => {
                let mut piv = j;
                let mut max_norm = cur[j];
                for (c, &cn) in cur.iter().enumerate().skip(j + 1) {
                    if cn > max_norm {
                        max_norm = cn;
                        piv = c;
                    }
                }
                piv
            }
        };
        let b = j - start;
        if blocked && b == 0 && !norms_in_blocked_range(&cur[j..]) {
            blocked = false;
        }
        if pivot != j {
            let (left, right) = flat.split_at_mut(pivot * m);
            left[j * m..(j + 1) * m].swap_with_slice(&mut right[..m]);
            if let Some(order) = &mut permutation {
                order.swap(j, pivot);
            }
            cur.swap(j, pivot);
            original.swap(j, pivot);
            if blocked {
                // The row of F travels with its not-yet-updated column.
                for col in f[..p * b].chunks_exact_mut(p) {
                    col.swap(j, pivot);
                }
            }
        }
        let end = j + 1;
        let (left, right) = flat.split_at_mut(end * m);
        let (prev, col) = left.split_at_mut(j * m);
        let current = &mut col[j..];
        let panel = if blocked {
            Some(MatRef::from_col_major_slice(prev, m, j)?.submatrix(j, start, m - j, b)?)
        } else {
            None
        };
        if let Some(v) = panel
            && b != 0
        {
            let mut coeff = [0.; PIV_NB];
            for (dst, c) in coeff[..b].iter_mut().zip(f.chunks_exact(p)) {
                *dst = c[j];
            }
            gemv_panel_into(1., current, -1., v, &coeff[..b])?;
        }
        let (beta, tau) = householder_reflector(current);
        if !beta.is_finite() || !tau.is_finite() {
            return Err(Error::NumericalInstability {
                detail: format!("ColPivQr Householder reflector failed at step {j}"),
            });
        }
        if permutation.is_none() {
            if j == 0 {
                first = beta.abs();
            }
            if !exceeds_rel_threshold(beta.abs(), tol_rel, first) {
                return Ok(j);
            }
        }
        *tau_slot = tau;

        let mut cancel = false;
        if let Some(previous) = panel {
            if end < p {
                let (c_flag, next_piv, _) = expose_row_and_downdate(
                    par, right, m, j, k, previous, tau, current, row, f, cur, original, tol3z,
                )?;
                cancel = c_flag;
                if !cancel {
                    cached_pivot = Some(next_piv);
                }
            }
            current[0] = beta;
        } else {
            if tau != 0.0 && !right.is_empty() {
                let rest = MatMut::from_col_major_slice_mut(right, m, p - end)?;
                update_columns(tau, &current[1..], rest, j, par)?;
            }
            current[0] = beta;
            let (c_flag, next_piv) = with_fma(
                #[inline(always)]
                || {
                    let mut c_flag = false;
                    let mut next_piv = end;
                    let mut next_max = -1.0_f64;
                    for (off, col_r) in right.chunks_exact(m).enumerate() {
                        let c = end + off;
                        let r_jc = col_r[j];
                        if !r_jc.is_finite() {
                            return Err(Error::NumericalInstability {
                                detail: format!("ColPivQr produced non-finite R[{j}, {c}]"),
                            });
                        }
                        if end < k && cur[c] != 0.0 {
                            let ratio = (r_jc.abs() / cur[c]).min(1.0);
                            let remaining = (1.0 - ratio) * (1.0 + ratio);
                            let scale = cur[c] / original[c];
                            if remaining * scale * scale <= tol3z {
                                cur[c] = -1.0;
                                c_flag = true;
                            } else {
                                cur[c] *= remaining.sqrt();
                            }
                        }
                        if cur[c] > next_max {
                            next_max = cur[c];
                            next_piv = c;
                        }
                    }
                    Ok((c_flag, next_piv))
                },
            )?;
            cancel = c_flag;
            if !cancel && end < p {
                cached_pivot = Some(next_piv);
            }
        }

        if blocked && (cancel || b + 1 == nb) {
            if end < p && end < m {
                let v = MatRef::from_col_major_slice(left, m, end)?.submatrix(
                    end,
                    start,
                    m - end,
                    b + 1,
                )?;
                let coeff = MatRef::from_col_major_slice(&f[..p * (b + 1)], p, b + 1)?.submatrix(
                    end,
                    0,
                    p - end,
                    b + 1,
                )?;
                let tail = MatMut::from_col_major_slice_mut(right, m, p - end)?.submatrix_mut(
                    end,
                    0,
                    m - end,
                    p - end,
                )?;
                gemm_into_with_frame(1., tail, -1., v, coeff.transpose(), par, frame.reborrow())?;
            }
            start = end;
            blocked = k - end >= min_block;
        }
        if cancel {
            cached_pivot = None;
            for (off, col_r) in right.chunks_exact(m).enumerate() {
                let c = end + off;
                if cur[c] < 0.0 {
                    let exact = l2_norm(&col_r[end..]);
                    if !exact.is_finite() {
                        return Err(Error::NumericalInstability {
                            detail: format!(
                                "ColPivQr tail norm recomputation overflowed at col {c}"
                            ),
                        });
                    }
                    cur[c] = exact;
                    original[c] = exact;
                    if blocked
                        && exact != 0.0
                        && !(-BLOCKED_EXP_LIMIT..=BLOCKED_EXP_LIMIT)
                            .contains(&ilog2_floor_pos(exact))
                    {
                        blocked = false;
                    }
                }
            }
        }
    }
    Ok(k)
}

struct PreparedDesign {
    nonzero: bool,
    ordinary: bool,
    try_unpivoted: bool,
}

fn missing_blocks() -> Error {
    Error::InvalidInput {
        detail: "internal QR block storage is missing".to_owned(),
    }
}

impl ColPivQr {
    // A failed allocation leaves the cache empty so a later call can retry.
    pub(super) fn wy(&self, ws: &mut Workspace) -> Result<&Mat<f64>> {
        if let Some(t) = self.t_factors.get() {
            return Ok(t);
        }
        let k = self.taus.len();
        let mut t = Mat::try_zeros(wy_width(self.nrows, self.ncols), k)?;
        build_all_compact_wy_blocks(self.qr.as_ref(), &self.taus, t.as_mut(), ws)?;
        // A concurrent reader may already have installed an equivalent factor.
        let _ = self.t_factors.set(t);
        self.t_factors.get().ok_or_else(missing_blocks)
    }

    fn prepare_scaled_matrix(&mut self, a: MatRef<'_, f64>) -> Result<PreparedDesign> {
        let m = a.nrows();
        let scaled = &mut self.qr;
        let col_exps = &mut self.col_exps;
        copy_design(a, scaled.as_mut())?;
        let flat = scaled
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "internal ColPivQr matrix is not column-major".to_owned(),
            })?;

        if self.equilibrated {
            let mut any_nonzero = false;
            let mut ordinary = true;
            for (j, exp_slot) in col_exps.iter_mut().enumerate() {
                let col_slice = &mut flat[j * m..(j + 1) * m];
                let col_max = peak(col_slice);
                if col_max == 0.0 {
                    *exp_slot = 0;
                    continue;
                }
                any_nonzero = true;
                let e_max = ilog2_floor_pos(col_max);
                if (-1022..=1023).contains(&-e_max) {
                    let multiplier = crate::pow2_f64(-e_max);
                    for x in col_slice.iter_mut() {
                        *x *= multiplier;
                    }
                } else {
                    for x in col_slice.iter_mut() {
                        *x = scale_by_pow2_exp(*x, -e_max);
                    }
                }
                let unit_norm = l2_norm(col_slice);
                if !unit_norm.is_finite() || unit_norm == 0.0 {
                    return Err(Error::NumericalInstability {
                        detail: format!(
                            "ColPivQr::factor_equilibrated column {j} norm failed ({unit_norm})"
                        ),
                    });
                }
                let e_norm = ilog2_floor_pos(unit_norm);
                let total_exp = e_max.saturating_add(e_norm);
                // Scale the original values once. Reusing the intermediate
                // column here could round a subnormal entry a second time.
                if let Some(src) = a.col(j)?.try_as_col_major_slice()
                    && (-1022..=1022).contains(&total_exp)
                {
                    let multiplier = crate::pow2_f64(-total_exp);
                    for (dst, &x) in col_slice.iter_mut().zip(src) {
                        *dst = x * multiplier;
                        ordinary &= (x == 0.) | (dst.abs() > f64::MIN_POSITIVE);
                    }
                } else {
                    for (i, dst) in col_slice.iter_mut().enumerate() {
                        let x = a[(i, j)];
                        *dst = scale_by_pow2_exp(x, -total_exp);
                        ordinary &= x == 0. || dst.abs() > f64::MIN_POSITIVE;
                    }
                }
                *exp_slot = total_exp;
            }
            return Ok(PreparedDesign {
                nonzero: any_nonzero,
                ordinary,
                try_unpivoted: true,
            });
        }

        let scaling = scale_design(scaled)?;
        let (exponent, try_unpivoted) = scaling.unwrap_or((0, false));
        col_exps.fill(exponent);
        Ok(PreparedDesign {
            nonzero: scaling.is_some(),
            ordinary: true,
            try_unpivoted,
        })
    }

    fn try_blocked_unpivoted(
        &mut self,
        tol_rel: f64,
        par: Par,
        col_sq: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<Option<f64>> {
        let fast_ratio = BLOCKED_FAST_MIN_RATIO.max(10.0 * tol_rel);
        if use_direct_panel(self.nrows, self.ncols) {
            let Some(max_diag) = self.try_direct(fast_ratio, par)? else {
                return Ok(None);
            };
            if !separated_columns(self.qr.as_ref(), tol_rel, ws)? {
                return Ok(None);
            }
            if let Some(t) = self.t_factors.get_mut() {
                build_all_compact_wy_blocks(self.qr.as_ref(), &self.taus, t.as_mut(), ws)?;
            }
            return Ok(Some(max_diag));
        }
        let qr = &mut self.qr;
        let (m, p) = qr.shape();
        let mut t_factors = self.t_factors.get_mut();
        let taus = &mut self.taus;
        let mut b0 = 0_usize;
        let mut max_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        let panel_width = match t_factors.as_deref() {
            Some(t) => t.nrows(),
            None => wy_width(m, p),
        };
        let mut t_stack = [0.0_f64; QR_NB * QR_NB];
        while b0 < p {
            let kb = (p - b0).min(panel_width);
            let b1 = b0 + kb;
            let sub_rows = m - b0;

            {
                let sub = qr.as_mut().submatrix_mut(b0, b0, sub_rows, p - b0)?;
                let (mut panel, mut trailing) = sub.split_at_col_mut(kb)?;

                if let Some(t_mat) = t_factors.as_deref_mut() {
                    let mut t_blk = t_mat.as_mut().submatrix_mut(0, b0, kb, kb)?;
                    if !factor_panel_and_t_col_major(
                        panel.reborrow_mut(),
                        &mut taus[b0..b1],
                        Some(t_blk.reborrow_mut()),
                        Some((&mut min_diag, &mut max_diag, fast_ratio)),
                    )? {
                        return Ok(None);
                    }
                    if b1 < p {
                        let t_blk_ref = t_blk.as_ref();
                        if trailing.ncols() > DIRECT_WY_MAX_NRHS
                            || apply_block_direct_col_major(
                                panel.as_ref(),
                                t_blk_ref,
                                None,
                                trailing.reborrow_mut(),
                                true,
                                false,
                            ) != DirectApplyStatus::Applied
                        {
                            apply_block_householder_transpose_left_in_place(
                                panel.as_ref(),
                                t_blk_ref,
                                trailing.reborrow_mut(),
                                par,
                                ws,
                            )?;
                        }
                    }
                } else if b1 < p {
                    let mut t_blk =
                        MatMut::from_col_major_slice_mut(&mut t_stack[..kb * kb], kb, kb)?;
                    if !factor_panel_and_t_col_major(
                        panel.reborrow_mut(),
                        &mut taus[b0..b1],
                        Some(t_blk.reborrow_mut()),
                        Some((&mut min_diag, &mut max_diag, fast_ratio)),
                    )? {
                        return Ok(None);
                    }
                    if trailing.ncols() > DIRECT_WY_MAX_NRHS
                        || apply_block_direct_col_major(
                            panel.as_ref(),
                            t_blk.as_ref(),
                            None,
                            trailing.reborrow_mut(),
                            true,
                            false,
                        ) != DirectApplyStatus::Applied
                    {
                        apply_block_householder_transpose_left_in_place(
                            panel.as_ref(),
                            t_blk.as_ref(),
                            trailing.reborrow_mut(),
                            par,
                            ws,
                        )?;
                    }
                } else if !factor_panel_and_t_col_major(
                    panel.reborrow_mut(),
                    &mut taus[b0..b1],
                    None,
                    Some((&mut min_diag, &mut max_diag, fast_ratio)),
                )? {
                    return Ok(None);
                }

                if b1 < p {
                    // Pythagorean trailing-norm early abort: downdate `col_sq[c] -= ||R[b0..b1, c]||^2`
                    // and verify with exact `l2_norm` whenever the downdate drops to or below
                    // `(fast_ratio * max_diag)^2`. True drops abort immediately (e.g. `50kx20`
                    // aborts after panel 0), while cancellation refreshes `col_sq[c] = exact^2`
                    // (`0` false aborts).
                    let rows = m - b1;
                    let thresh = fast_ratio * max_diag;
                    let thresh_sq = thresh * thresh;
                    let limit = (0.5 * thresh) / (rows as f64).sqrt();
                    for j in 0..trailing.ncols() {
                        let c = b1 + j;
                        let sq = col_sq[c];
                        if sq > 0.0 && sq.is_finite() {
                            let mut r_sq = 0.0_f64;
                            for r in 0..kb {
                                let v = trailing[(r, j)];
                                r_sq += v * v;
                            }
                            let rem_sq = sq - r_sq;
                            if rem_sq <= thresh_sq || !rem_sq.is_finite() {
                                if let Some(tail) = trailing.col_slice_mut(kb, j, rows) {
                                    let exact = l2_norm(tail);
                                    if exact <= thresh {
                                        return Ok(None);
                                    }
                                    col_sq[c] = exact * exact;
                                }
                            } else {
                                col_sq[c] = rem_sq;
                            }
                        } else if trailing[(kb + j, j)].abs() <= limit
                            && let Some(tail) = trailing.col_slice_mut(kb, j, rows)
                            && tail.iter().all(|x| x.abs() <= limit)
                        {
                            return Ok(None);
                        }
                    }
                }
            }
            b0 = b1;
        }

        if separated_columns(qr.as_ref(), tol_rel, ws)? {
            Ok(Some(max_diag))
        } else {
            Ok(None)
        }
    }

    fn factor_pivoted(&mut self, tol_rel: f64, par: Par, ws: &mut Workspace) -> Result<f64> {
        let qr = &mut self.qr;
        let k = self.taus.len();
        factor_pivoted_columns(
            qr,
            &mut self.taus,
            Some(&mut self.col_perm),
            tol_rel,
            par,
            ws,
        )?;

        let mut max_diag = 0.0_f64;
        for i in 0..k {
            let d = qr[(i, i)].abs();
            if !d.is_finite() {
                return Err(Error::NumericalInstability {
                    detail: format!("ColPivQr produced non-finite R[{i}, {i}]"),
                });
            }
            max_diag = max_diag.max(d);
        }
        let effective_tol = tol_rel * max_diag;
        if !effective_tol.is_finite() {
            return Err(Error::NumericalInstability {
                detail: "ColPivQr absolute rank threshold overflowed".to_owned(),
            });
        }
        let mut rank = 0_usize;
        if max_diag > 0.0 {
            for i in 0..k {
                if exceeds_rel_threshold(qr[(i, i)].abs(), tol_rel, max_diag) {
                    rank = i + 1;
                } else {
                    break;
                }
            }
        }

        if let Some(t) = self.t_factors.get_mut() {
            build_all_compact_wy_blocks(qr.as_ref(), &self.taus, t.as_mut(), ws)?;
        }
        self.rank = rank;
        Ok(effective_tol)
    }

    // The strict lower triangle starts zero on allocation or resize.
    // This method overwrites only the upper trapezoid. All other writers
    // either zero the entire matrix or replace it with a clean R.
    fn extract_clean_r(&mut self, scaled_tol: f64) -> f64 {
        let qr = self.qr.as_ref();
        let col_exps = &self.col_exps;
        let equilibrated = self.equilibrated;
        let rank = self.rank;
        let r_mat = &mut self.r_mat;
        let (k, p) = r_mat.shape();
        let uniform_exp = if equilibrated { 0 } else { col_exps[0] };
        if uniform_exp == 0
            && let Some(src) = qr.try_as_col_major_slice()
            && let Some(dst) = r_mat.try_as_col_major_slice_mut()
        {
            for (j, (q, r)) in src
                .chunks_exact(qr.nrows())
                .zip(dst.chunks_exact_mut(k))
                .enumerate()
            {
                let n = (j + 1).min(k);
                r[..n].copy_from_slice(&q[..n]);
            }
            return scaled_tol;
        }

        // For un-equilibrated factorizations that applied a uniform global shift `g`, restore the
        // true unscaled `R` and `effective_tol` whenever all entries remain finite and active
        // pivots remain strictly nonzero.
        if uniform_exp != 0 {
            let mut can_unscale = true;
            for j in 0..p {
                for i in 0..=j.min(k - 1) {
                    let v = scale_by_pow2_exp(qr[(i, j)], uniform_exp);
                    if !v.is_finite() {
                        can_unscale = false;
                        break;
                    }
                    r_mat[(i, j)] = v;
                }
                if !can_unscale {
                    break;
                }
            }
            if can_unscale && (rank == 0 || r_mat[(rank - 1, rank - 1)] != 0.0) {
                let unscaled_tol = scale_by_pow2_exp(scaled_tol, uniform_exp);
                if unscaled_tol.is_finite() {
                    return unscaled_tol;
                }
            }
        }

        for j in 0..p {
            for i in 0..=j.min(k - 1) {
                r_mat[(i, j)] = qr[(i, j)];
            }
        }
        scaled_tol
    }
}

impl ColPivQrBuffer {
    pub(super) fn compute(
        &mut self,
        a: MatRef<'_, f64>,
        tol: Option<f64>,
        par: Par,
        equilibrated: bool,
        ws: &mut Workspace,
        reusable: bool,
    ) -> Result<()> {
        validate_non_empty_mat(a)?;
        let (m, p) = a.shape();
        let short = compact::short(m, p);
        let peak_screen = !equilibrated
            && !short
            && m >= p
            && m.saturating_mul(p) >= 4_096
            && compact::peak_screen(a, par, BLOCKED_FAST_MIN_RATIO, GLOBAL_SHIFT_EXP_THRESH);
        let unshifted = peak_screen || (!equilibrated && short && compact::unshifted(a));
        if !unshifted {
            validate_finite_mat_named("a", a)?;
        }
        let k = m.min(p);
        let tol_rel = tol.unwrap_or_else(|| default_rel_tol(m, p));
        validate_rel_tol("tol_rel", tol_rel)?;
        if reusable {
            prepare_workspace(m, p, par, ws)?;
        }

        let out = &mut self.output;
        if let Some(design) = out.design.take() {
            self.spare = design.into_matrix();
        }
        let copied = if !reusable
            && peak_screen
            && let Some((flat, stride)) = a.try_strided_col_major()
        {
            out.qr = Mat::try_from_fn_with_par(m, p, par, |i, j| flat[j * stride + i])?;
            true
        } else {
            resize_mat(&mut out.qr, m, p)?;
            false
        };
        let direct_r = copied && p > QR_NB;
        if !direct_r {
            resize_mat(&mut out.r_mat, k, p)?;
        }
        // A single panel needs only the packed reflectors for vector solves.
        // After any block operation, reuse and refresh its cached T in place.
        if p > QR_NB || out.t_factors.get().is_some() {
            out.t_factors.get_or_init(Mat::default);
            let blocks = out.t_factors.get_mut().ok_or_else(missing_blocks)?;
            resize_mat(blocks, wy_width(m, p), k)?;
        }
        resize(&mut out.taus, k, 0.)?;
        resize(&mut out.col_perm, p, 0)?;
        resize(&mut out.col_exps, p, 0)?;
        resize(&mut self.col_sq, p, 0.)?;
        for (j, col) in out.col_perm.iter_mut().enumerate() {
            *col = j;
        }
        out.nrows = m;
        out.ncols = p;
        out.equilibrated = equilibrated;
        out.rank = 0;
        out.effective_tol = 0.0;

        let PreparedDesign {
            nonzero,
            ordinary,
            try_unpivoted,
        } = if unshifted {
            if !copied {
                copy_design(a, out.qr.as_mut())?;
            }
            out.col_exps.fill(0);
            PreparedDesign {
                nonzero: true,
                ordinary: true,
                try_unpivoted: true,
            }
        } else {
            out.prepare_scaled_matrix(a)?
        };
        let attempt = try_unpivoted && m >= p;
        let keep_design = equilibrated && ordinary && m >= p;
        if reusable || !ordinary || (keep_design && nonzero) {
            resize_mat(&mut self.spare, m, p)?;
        }
        if !nonzero {
            out.r_mat.as_mut().fill(0.);
            if let Some(t) = out.t_factors.get_mut() {
                t.as_mut().fill(0.);
            }
            out.taus.fill(0.);
            return Ok(());
        }

        let blocked = if attempt {
            if keep_design {
                self.spare.as_mut().copy_from(out.qr.as_ref())?;
            }
            // Seed `col_sq` for Pythagorean early-abort screening when blocked unpivoted runs.
            if !use_direct_panel(m, p)
                && let Some(qr_flat) = out.qr.as_ref().try_as_col_major_slice()
            {
                with_fma(
                    #[inline(always)]
                    || {
                        for (slot, col) in self.col_sq.iter_mut().zip(qr_flat.chunks_exact(m)) {
                            let (chunks, rem) = col.as_chunks::<4>();
                            let mut s = [0.0_f64; 4];
                            for ch in chunks {
                                for lane in 0..4 {
                                    s[lane] = ch[lane].mul_add(ch[lane], s[lane]);
                                }
                            }
                            let mut tail = 0.0_f64;
                            for &v in rem {
                                tail = v.mul_add(v, tail);
                            }
                            let sq = ((s[0] + s[1]) + (s[2] + s[3])) + tail;
                            *slot = if sq.is_finite() && sq > f64::MIN_POSITIVE {
                                sq
                            } else {
                                0.0
                            };
                        }
                    },
                );
            } else {
                self.col_sq.fill(0.0);
            }
            out.try_blocked_unpivoted(tol_rel, par, &mut self.col_sq, ws)?
        } else {
            None
        };
        let scaled_tol = if let Some(max_diag) = blocked {
            out.rank = p;
            tol_rel * max_diag
        } else {
            if attempt {
                if keep_design {
                    // Preserve the original column order for possible refinement.
                    out.qr.as_mut().copy_from(self.spare.as_ref())?;
                } else if !equilibrated && out.col_exps[0] == 0 {
                    // No shift was applied, so the original is the working design.
                    copy_design(a, out.qr.as_mut())?;
                } else {
                    out.prepare_scaled_matrix(a)?;
                }
            }
            out.factor_pivoted(tol_rel, par, ws)?
        };
        out.effective_tol = if direct_r {
            out.r_mat = compact::owned_r(out.qr.as_ref(), par)?;
            scaled_tol
        } else {
            out.extract_clean_r(scaled_tol)
        };
        if !ordinary && out.rank > 0 {
            self.spare.as_mut().copy_from(a)?;
            out.design = Some(Design::Original(core::mem::take(&mut self.spare)));
        } else if keep_design && out.rank == p {
            out.design = Some(Design::Scaled(core::mem::take(&mut self.spare)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ColPivQr, ColPivQrBuffer, Design, Mat, Par, QR_NB, Workspace};
    use linearspan_core::Col;

    fn assert_same_factor(got: &ColPivQr, expected: &ColPivQr) {
        assert_eq!(got.rank, expected.rank);
        assert_eq!(got.col_perm, expected.col_perm);
        assert_eq!(got.col_exps, expected.col_exps);
        assert_eq!(
            got.effective_tol.to_bits(),
            expected.effective_tol.to_bits()
        );
        assert_eq!(got.design, expected.design);
        assert_eq!(got.taus, expected.taus);
        for (left, right) in [
            (&got.qr, &expected.qr),
            (&got.r_mat, &expected.r_mat),
            (
                got.wy(&mut Workspace::new()).unwrap(),
                expected.wy(&mut Workspace::new()).unwrap(),
            ),
        ] {
            assert_eq!(left.shape(), right.shape());
            let bits = |a: &Mat<f64>| {
                a.try_as_col_major_slice()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(left), bits(right));
        }
    }

    #[test]
    fn subnormal_scaling_rounds_once_and_retains_the_original_design() {
        // The original values have e_max=1, e_norm=2. Dividing the final
        // entry by 2 and then by 4 gives 0. A single division by 8 gives 1 ulp.
        let a = Mat::from_fn(17, 1, |i, _| if i < 16 { 2.0 } else { f64::from_bits(5) });
        let mut qr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
        assert!(matches!(qr.design, Some(Design::Original(_))));
        assert_eq!(qr.col_scale_exponents(), &[3]);
        let prepared = qr.prepare_scaled_matrix(a.as_ref()).unwrap();
        assert!(prepared.nonzero && !prepared.ordinary);
        assert_eq!(qr.qr[(16, 0)].to_bits(), 1);
    }

    #[test]
    fn diagonal_bound_selects_pivoting_without_dropping_small_columns() {
        for j in [0, 1, 3] {
            let mut a = Mat::from_fn(7, 4, |i, c| {
                if i != c {
                    0.
                } else if c == j {
                    1e-11
                } else {
                    1.
                }
            });
            let (_, attempt) = super::scale_design(&mut a).unwrap().unwrap();
            // With a small first column the bound can be inconclusive.
            assert_eq!(attempt, j == 0);
            let qr = ColPivQr::factor(a.as_ref()).unwrap();
            assert_eq!(qr.rank(), 4);
            assert_eq!(qr.pivot_order()[3], j);
            assert_eq!(
                ColPivQr::factor_with_tol(a.as_ref(), 1e-10).unwrap().rank(),
                3
            );
        }
    }

    #[test]
    fn rejected_panel_replays_global_and_lossy_column_scaling() {
        // A dependent nonzero final column passes the peak screen but
        // forces pivoting after the first reflector overwrote the copy.
        // Only the equilibrated case keeps the original matrix for projection.
        let scale = crate::pow2_f64(600);
        for equilibrated in [false, true] {
            let a = Mat::from_fn_row_major(5, 3, |i, j| match (i, j) {
                (1, 0 | 2) => scale,
                (0, 1) => 1.5 * scale,
                (4, 0) if equilibrated => f64::from_bits(1),
                _ => 0.0,
            });
            let mut slot = ColPivQrBuffer::default();
            slot.compute(
                a.as_ref(),
                None,
                Par::Seq,
                equilibrated,
                &mut Workspace::new(),
                false,
            )
            .unwrap();
            assert_eq!(slot.spare.shape(), (0, 0));
            let qr = slot.output;
            assert_eq!(qr.rank, 2);
            assert_eq!(qr.col_perm, [1, 0, 2]);
            assert_eq!(qr.qr[(0, 0)], 1.5);
            assert_eq!(qr.qr[(1, 1)], 1.0);
            assert_eq!(qr.taus, [0.0; 3]);
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn tall_panel_matches_individual_reflectors_and_reuses_staging() {
        for m in [256, 257, 264, 16_417, 32_769] {
            let p = 13;
            let input = Mat::from_fn(m + 2, p + 2, |i, j| {
                if i == 0 || j == 0 {
                    return f64::NAN;
                }
                let value = ((i * 79 + j * 5 + i * j * 71) % 257) as f64 - 128.;
                value / 1024. + if i == j { 16. } else { 0. }
            });
            let a = input.as_ref().submatrix(1, 1, m, p).unwrap();
            let mut reference = a.to_owned_mat();
            let flat = reference.try_as_col_major_slice_mut().unwrap();
            for j in 0..p {
                let (left, right) = flat.split_at_mut((j + 1) * m);
                let pivot = &mut left[j * m + j..];
                let (beta, tau) = super::householder_reflector(pivot);
                for col in right.chunks_exact_mut(m) {
                    super::super::apply_householder_to_slice(tau, &pivot[1..], &mut col[j..])
                        .unwrap();
                }
                pivot[0] = beta;
            }
            let expected = ColPivQr::factor_with_par(a, Par::Seq).unwrap();
            for (idx, (&got, &want)) in expected
                .qr
                .try_as_col_major_slice()
                .unwrap()
                .iter()
                .zip(flat.iter())
                .enumerate()
            {
                let tol = (m as f64).sqrt().max(16.0) * f64::EPSILON * (1.0 + want.abs());
                assert!(
                    (got - want).abs() <= tol,
                    "m={m} idx={idx}: got={got:e} want={want:e} diff={:e} tol={tol:e}",
                    (got - want).abs()
                );
            }
            let parallel = ColPivQr::factor_with_par(a, Par::Threads(4)).unwrap();
            assert_same_factor(&parallel, &expected);
            let mut slot = ColPivQrBuffer::default();
            let mut ws = Workspace::new();
            let zero = Mat::<f64>::zeros(m, p);
            ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            let cap = ws.capacity_bytes();
            let scaled =
                ColPivQr::factor_equilibrated_into(a, None, Par::Threads(4), &mut slot, &mut ws)
                    .unwrap();
            assert!(scaled.design.is_some());
            let got = ColPivQr::factor_into(a, None, Par::Seq, &mut slot, &mut ws).unwrap();
            assert_same_factor(got, &expected);
            assert_eq!(ws.capacity_bytes(), cap);
        }
    }

    #[test]
    fn rolling_qr_reuses_zero_warmup_across_panels_layouts_and_ranks() {
        let mut slot = ColPivQrBuffer::default();
        let mut ws = Workspace::new();
        let n = QR_NB + 3;
        for (m, p) in [(n + 7, n), (n, n + 7), (n, n)] {
            let zero = Mat::zeros(m, p);
            ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            let capacity = ws.capacity_bytes();
            let padded = Mat::from_fn_row_major(m + 2, p + 2, |i, j| {
                if i == j {
                    2.
                } else {
                    ((i * 31 + j * 7) % 19) as f64 / 1024.
                }
            });
            let full = padded.as_ref().submatrix(1, 1, m, p).unwrap();
            let deficient = Mat::from_fn(m, p, |i, j| if j == 0 { 0. } else { full[(i, j)] });
            for (a, eq, par) in [
                (full, true, Par::Seq),
                (deficient.as_ref(), false, Par::Seq),
                (zero.as_ref(), true, Par::Seq),
                (full, false, Par::Threads(2)),
                (full, true, Par::Auto),
            ] {
                let got = if eq {
                    ColPivQr::factor_equilibrated_into(a, None, par, &mut slot, &mut ws).unwrap()
                } else {
                    ColPivQr::factor_into(a, None, par, &mut slot, &mut ws).unwrap()
                };
                let expected = if eq {
                    ColPivQr::factor_equilibrated_with_tol_and_par(
                        a,
                        super::default_rel_tol(m, p),
                        Par::Seq,
                    )
                } else {
                    ColPivQr::factor_with_par(a, Par::Seq)
                }
                .unwrap();
                assert_same_factor(got, &expected);
                if par == Par::Seq {
                    assert_eq!(ws.capacity_bytes(), capacity);
                }
            }
        }
    }

    #[test]
    fn rolling_qr_retries_after_validation_and_late_failure() {
        let mut slot = ColPivQrBuffer::default();
        let mut ws = Workspace::new();
        let tiny = crate::pow2_f64(-32);
        let a = Mat::from_row_major_slice(&[1., 3., 0., tiny], 2, 2).unwrap();
        let b = Col::from_slice(&[5., 2. * tiny]);
        let invalid = Mat::from_row_major_slice(&[1., f64::NAN, 0., 2.], 2, 2).unwrap();
        for attempt in 0..3 {
            match attempt {
                0 => {}
                1 => assert!(
                    ColPivQr::factor_into(invalid.as_ref(), None, Par::Seq, &mut slot, &mut ws)
                        .is_err()
                ),
                _ => assert!(matches!(
                    ColPivQr::factor_into(a.as_ref(), Some(f64::MAX), Par::Seq, &mut slot, &mut ws),
                    Err(linearspan_core::Error::NumericalInstability { .. })
                )),
            }
            let qr = ColPivQr::factor_equilibrated_into(
                a.as_ref(),
                Some(0.),
                Par::Seq,
                &mut slot,
                &mut ws,
            )
            .unwrap();
            assert_eq!(qr.pivot_order(), &[1, 0]);
            assert!(qr.design.is_some());
            let mut x = Col::zeros(2);
            qr.solve_ls_into(b.as_ref(), x.as_mut(), &mut ws).unwrap();
            assert!((x[0] + 1.).abs() < 1e-12 && (x[1] - 2.).abs() < 1e-12);
        }
        let lossy = Mat::from_row_major_slice(&[1e300, 0., f64::from_bits(1), 1.], 2, 2).unwrap();
        let qr =
            ColPivQr::factor_equilibrated_into(lossy.as_ref(), None, Par::Seq, &mut slot, &mut ws)
                .unwrap();
        assert_eq!(qr.rank(), 2);
        assert!(matches!(qr.design, Some(Design::Original(_))));
    }

    #[test]
    fn identity_reflector_still_removes_the_pivot_row_from_trailing_norms() {
        // The first reflector is the identity. Removing row 0 still changes
        // the trailing norms from (9, 1) to (0, 1) and requires a column swap.
        let a = Mat::from_row_major_slice(&[10., 9., 0., 0., 0., 1., 0., 0., 0.], 3, 3).unwrap();
        let qr = ColPivQr::factor(a.as_ref()).unwrap();
        assert_eq!(qr.rank(), 2);
        let basis = crate::orthonormal_basis(a.as_ref(), 1e-12).unwrap();
        assert_eq!(basis.shape(), (3, 2));
        assert_eq!(qr.pivot_order(), &[0, 2, 1]);
        let b = linearspan_core::Col::from_slice(&[10., 2., 0.]);
        let x = qr.solve_ls(b.as_ref()).unwrap();
        assert_eq!(x.as_slice(), &[1., 0., 2.]);
        assert_eq!(qr.hat_diag().unwrap(), &[1., 1., 0.]);
        let g = qr.xtx_pinv().unwrap();
        assert!((g[(0, 0)] - 0.01).abs() < 1e-17);
        assert_eq!(g[(1, 1)], 0.0);
        assert_eq!(g[(2, 2)], 1.0);
    }

    #[test]
    fn qr_zero_tolerance_retains_directions_across_wide_exponent_spans() {
        for (hi, lo) in [
            (crate::pow2_f64(500), crate::pow2_f64(-600)),
            (crate::pow2_f64(1023), f64::from_bits(3)),
        ] {
            let a = Mat::from_row_major_slice(&[hi, 0., 0., lo], 2, 2).unwrap();
            let qr = ColPivQr::factor_with_tol(a.as_ref(), 0.0).unwrap();
            assert_eq!(qr.rank(), 2);
            assert_eq!(qr.r_factor()[(1, 1)], lo);
            assert_eq!(crate::orthonormal_basis(a.as_ref(), 0.).unwrap().ncols(), 2);
            assert_eq!(ColPivQr::factor(a.as_ref()).unwrap().rank(), 1);
        }
        let a = Mat::from_row_major_slice(&[2., 0., 0., 1.], 2, 2).unwrap();
        assert!(matches!(
            ColPivQr::factor_with_tol(a.as_ref(), f64::MAX),
            Err(linearspan_core::Error::NumericalInstability { .. })
        ));
    }

    #[test]
    fn unit_diagonals_can_hide_nearly_dependent_columns() {
        // For columns (1,0) and (M,1) the CPQR pivot ratio is 1/(M²+1).
        let a = Mat::from_row_major_slice(&[1., 1024., 0., 1.], 2, 2).unwrap();
        for (tol, rank) in [
            (0.0, 2),
            (crate::pow2_f64(-21), 2),
            (crate::pow2_f64(-20), 1),
        ] {
            let qr = ColPivQr::factor_with_tol(a.as_ref(), tol).unwrap();
            assert_eq!(qr.rank(), rank);
            if rank == 1 {
                assert_eq!(qr.independent_columns(), &[1]);
            }
        }
        let a = Mat::from_row_major_slice(&[1., 1e16, 0., 1.], 2, 2).unwrap();
        assert_eq!(ColPivQr::factor(a.as_ref()).unwrap().rank(), 1);
        let n = 60;
        // R^-1 has entries 2^(j-i-1) above the diagonal.
        let k = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.
            } else if i < j {
                -1.
            } else {
                0.
            }
        });
        assert_eq!(ColPivQr::factor(k.as_ref()).unwrap().rank(), n - 1);

        // A single signed probe of either triangular solve can cancel here.
        let m = crate::pow2_f64(19);
        let a = Mat::from_row_major_slice(
            &[
                1.,
                -1.,
                2. * m,
                -4. * m,
                0.,
                1.,
                -m,
                2. * m,
                0.,
                0.,
                1.,
                -1.,
                0.,
                0.,
                0.,
                1.,
            ],
            4,
            4,
        )
        .unwrap();
        assert_eq!(
            ColPivQr::factor_with_tol(a.as_ref(), crate::pow2_f64(-32))
                .unwrap()
                .rank(),
            3
        );
    }

    #[test]
    fn block_screen_retains_cancellation_and_rejects_true_growth() {
        let n = 145;
        let mut ws = linearspan_core::Workspace::new();
        // The inverse of the unit upper triangle of ones is bidiagonal.
        // Dropping signs before substitution would instead give 2^(n-1).
        // An overflowing squared norm must also fall back to pivoting.
        for (off, separated) in [(1., true), (-1., false), (f64::MAX, false)] {
            let r = Mat::from_fn(n, n, |i, j| {
                if i == j {
                    1.
                } else if i < j {
                    off
                } else {
                    0.
                }
            });
            assert_eq!(
                super::separated_columns(r.as_ref(), 1e-12, &mut ws).unwrap(),
                separated
            );
        }
    }

    #[test]
    fn padded_panels_reconstruct_extreme_scale_design_deterministically() {
        let p = QR_NB + 7;
        let m = p + 31;
        for scale in [1e-308, 1e300] {
            let a = Mat::from_fn_row_major(m, p, |i, j| {
                let offset = ((i * 17 + j * 13 + i * j) % 37) as f64 - 18.0;
                scale * (offset / 512.0 + if i == j { 2.0 } else { 0.0 })
            });
            let qr = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let repeat = ColPivQr::factor_with_par(a.as_ref(), Par::Auto).unwrap();
            assert_eq!(qr.rank(), p);
            assert!(qr.pivot_order().iter().copied().eq(0..p));

            // Build thin Q independently from the individual stored reflectors.
            let mut q = Mat::from_fn(m, p, |i, j| if i == j { 1.0 } else { 0.0 });
            for r in (0..p).rev() {
                assert_eq!(qr.taus[r].to_bits(), repeat.taus[r].to_bits());
                for j in 0..p {
                    let dot =
                        (r + 1..m).fold(q[(r, j)], |sum, i| qr.qr[(i, r)].mul_add(q[(i, j)], sum));
                    let coeff = qr.taus[r] * dot;
                    q[(r, j)] -= coeff;
                    for i in r + 1..m {
                        q[(i, j)] -= coeff * qr.qr[(i, r)];
                    }
                }
            }
            let mut residual = 0.0;
            let mut norm = 0.0;
            for j in 0..p {
                for i in 0..m {
                    assert_eq!(qr.qr[(i, j)].to_bits(), repeat.qr[(i, j)].to_bits());
                    let approx = (0..=j).fold(0.0, |sum, r| {
                        q[(i, r)].mul_add(qr.r_mat[(r, j)] / scale, sum)
                    });
                    let target = a[(i, j)] / scale;
                    residual += (approx - target).powi(2);
                    norm += target * target;
                }
                for i in 0..=j {
                    let gram = (0..m).fold(0.0, |sum, r| q[(r, i)].mul_add(q[(r, j)], sum));
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((gram - target).abs() < 1e-13);
                }
            }
            assert!((residual / norm).sqrt() < 1e-13);
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn delayed_pivots_recompute_after_identity_and_nontrivial_reflectors() {
        // The two small dependent columns occur on opposite sides of a
        // panel boundary. The first reflector is the identity. The second
        // update has a nonzero tail and must be committed on cancellation.
        let p = 2 * super::PIV_NB + 7;
        let m = 961;
        let base = Mat::from_fn(m, p, |i, j| {
            if j == 0 {
                return if i == 0 { 8. } else { 0. };
            }
            let d = if j == p - 7 { 4. } else { 2. };
            let perturb = ((i * 47 + j * 19 + i * j * 3) % 113) as f64 - 56.;
            perturb / 4096. + if i == j { d } else { 0. }
        });
        let input = Mat::from_fn_row_major(m + 2, p + 2, |i, j| {
            if i == 0 || i > m || j == 0 || j > p {
                return f64::NAN;
            }
            let (i, j) = (i - 1, j - 1);
            if j == 3 {
                0.5 * base[(i, 0)]
            } else if j == p - 2 {
                0.25 * base[(i, p - 7)] + if i == m - 1 { 1e-15 } else { 0. }
            } else {
                base[(i, j)]
            }
        });
        let a = input.as_ref().submatrix(1, 1, m, p).unwrap();
        let packed = a.to_owned_mat();
        let qr = ColPivQr::factor_with_par(packed.as_ref(), Par::Seq).unwrap();
        assert_eq!(qr.rank, p - 2);
        assert_eq!(&qr.col_perm[..2], &[0, p - 7]);
        assert_eq!(qr.taus[0], 0.);
        assert!(qr.taus[1] > 0.);
        assert!(!qr.independent_columns().contains(&3));
        assert!(!qr.independent_columns().contains(&(p - 2)));
        let mut slot = ColPivQrBuffer::default();
        let mut ws = Workspace::new();
        let zero = Mat::zeros(m, p);
        ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
        let cap = ws.capacity_bytes();
        let got = ColPivQr::factor_into(a, None, Par::Seq, &mut slot, &mut ws).unwrap();
        assert_same_factor(got, &qr);
        assert_eq!(ws.capacity_bytes(), cap);
        let got = ColPivQr::factor_into(a, None, Par::Threads(4), &mut slot, &mut ws).unwrap();
        assert_same_factor(got, &qr);
        let cols = packed.try_as_col_major_slice().unwrap();
        let mut err = 0.;
        let mut norm = 0.;
        for (i, &pi) in qr.col_perm.iter().enumerate() {
            for (j, &pj) in qr.col_perm.iter().enumerate().skip(i) {
                let gram =
                    linearspan_blas::dot(&cols[pi * m..(pi + 1) * m], &cols[pj * m..(pj + 1) * m])
                        .unwrap();
                let product =
                    (0..=i).fold(0., |sum, k| qr.r_mat[(k, i)].mul_add(qr.r_mat[(k, j)], sum));
                err += (gram - product).powi(2);
                norm += gram * gram;
            }
        }
        assert!((err / norm).sqrt() < 1e-13);
        let y = Col::from_fn(m, |i| (0..p).map(|j| a[(i, j)]).sum());
        let x = qr.solve_ls(y.as_ref()).unwrap();
        assert_eq!(x[3], 0.);
        assert_eq!(x[p - 2], 0.);
        for i in 0..m {
            let fit = (0..p).fold(0., |sum, j| a[(i, j)].mul_add(x[j], sum));
            assert!((fit - y[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn trailing_norm_rejects_the_first_panel_without_deciding_rank() {
        let n = QR_NB + 3;
        let mut a = Mat::identity(n, n);
        a[(0, n - 1)] = 1.0;
        a[(1, n - 1)] = -1.0;
        for (tail, rank) in [(0.0, n - 1), (1e-10, n)] {
            a[(n - 1, n - 1)] = tail;
            let mut qr = ColPivQr::factor(a.as_ref()).unwrap();
            assert_eq!(qr.rank(), rank);
            assert_eq!(qr.pivot_order()[0], n - 1);

            // Re-run the trial in isolation. The next panel is untouched.
            assert!(qr.prepare_scaled_matrix(a.as_ref()).unwrap().try_unpivoted);
            qr.taus.fill(f64::NAN);
            let mut col_sq: Vec<f64> = (0..n)
                .map(|j| (0..n).map(|i| qr.qr[(i, j)] * qr.qr[(i, j)]).sum())
                .collect();
            let mut ws = Workspace::new();
            let trial = qr
                .try_blocked_unpivoted(super::default_rel_tol(n, n), Par::Seq, &mut col_sq, &mut ws)
                .unwrap();
            assert!(trial.is_none());
            assert!(qr.taus[qr.t_factors.get().unwrap().nrows()].is_nan());
        }

        // A zero at the future diagonal alone must not trigger pivoting.
        let mut a = Mat::from_fn(n, n, |i, j| if i == (j + 1) % n { 1. } else { 0. });
        a[(1, 0)] = 0.5;
        let qr = ColPivQr::factor(a.as_ref()).unwrap();
        assert!(qr.pivot_order().iter().copied().eq(0..n));
    }

    #[test]
    fn near_dependent_final_panel_falls_back_to_pivoting() {
        let p = QR_NB + 3;
        let mut a = Mat::from_fn(p + 7, p, |i, j| if i == j { 1.0 } else { 0.0 });
        a[(p - 2, p - 2)] = 1e-14;
        a[(p + 3, p - 2)] = 1e-14;
        let qr = ColPivQr::factor_with_tol(a.as_ref(), 1e-12).unwrap();
        assert_eq!(qr.rank(), p - 1);
        assert_eq!(qr.pivot_order()[p - 1], p - 2);
    }

    #[test]
    fn neighboring_tall_panel_dimensions_match_pivoted_and_zero_alloc_into() {
        let cols_list: &[usize] = if cfg!(miri) {
            &[15, 16, 17, 19]
        } else {
            &[23, 24, 25, 31, 32, 47, 48, 49, 63, 64, 65, 80]
        };
        for &p in cols_list {
            let m = if cfg!(miri) { 70 } else { 180 };
            let a = Mat::from_fn(m, p, |i, j| {
                let noise = (((i * 53 + j * 29 + i * j * 7) % 197) as f64 - 98.0) / 512.0;
                if i == j { noise + 2.5 } else { noise }
            });
            let qr_seq = ColPivQr::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let qr_par = ColPivQr::factor_with_par(a.as_ref(), Par::Threads(4)).unwrap();
            assert_eq!(qr_seq.rank(), p);
            assert!(qr_seq.pivot_order().iter().copied().eq(0..p));
            assert_eq!(qr_seq.t_factors.get().is_none(), p <= QR_NB);
            assert_same_factor(&qr_par, &qr_seq);

            // Consistent LS residual and hat_diag trace match exact design.
            let beta = Col::from_fn(p, |j| if j % 2 == 0 { 1.0 } else { -0.5 });
            let y = Col::from_fn(m, |i| (0..p).map(|j| a[(i, j)] * beta[j]).sum());
            let sol = qr_seq.solve_ls(y.as_ref()).unwrap();
            for j in 0..p {
                assert!(
                    (sol[j] - beta[j]).abs() <= 1e-12,
                    "{m}x{p} col {j}: got {} expected {}",
                    sol[j],
                    beta[j]
                );
            }
            let h = qr_seq.hat_diag().unwrap();
            assert!((h.iter().sum::<f64>() - p as f64).abs() <= 1e-11);

            // Zero-warmup buffer & Workspace reuse (0 workspace growth).
            let mut slot = ColPivQrBuffer::default();
            let mut ws = Workspace::new();
            let zero = Mat::zeros(m, p);
            ColPivQr::factor_into(zero.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            let cap = ws.capacity_bytes();
            let reused =
                ColPivQr::factor_into(a.as_ref(), None, Par::Seq, &mut slot, &mut ws).unwrap();
            assert_eq!(ws.capacity_bytes(), cap, "{m}x{p} ws grew on reuse");
            assert_same_factor(reused, &qr_seq);

            // Rank-deficient (late duplicate final column) & ill-conditioned fallback.
            if !cfg!(miri) && matches!(p, 31 | 47 | 48 | 49 | 64) {
                let dup = Mat::from_fn(m, p, |i, j| a[(i, if j + 1 == p { 0 } else { j })]);
                let qr_dup = ColPivQr::factor_with_par(dup.as_ref(), Par::Seq).unwrap();
                let qr_dup_par = ColPivQr::factor_with_par(dup.as_ref(), Par::Threads(4)).unwrap();
                assert_eq!(qr_dup.rank(), p - 1);
                assert_same_factor(&qr_dup_par, &qr_dup);
                let reused_dup =
                    ColPivQr::factor_into(dup.as_ref(), None, Par::Seq, &mut slot, &mut ws)
                        .unwrap();
                assert_eq!(ws.capacity_bytes(), cap, "{m}x{p} ws grew on dup");
                assert_same_factor(reused_dup, &qr_dup);

                // Extreme scale (1e-300 & 1e300) on blocked p <= QR_NB and p > QR_NB.
                for &scale in &[1e-300_f64, 1e300] {
                    let scaled = Mat::from_fn(m, p, |i, j| a[(i, j)] * scale);
                    let qr_sc = ColPivQr::factor_with_par(scaled.as_ref(), Par::Seq).unwrap();
                    assert_eq!(qr_sc.rank(), p);
                    let y_sc = Col::from_fn(m, |i| y[i] * scale);
                    let x_sc = qr_sc.solve_ls(y_sc.as_ref()).unwrap();
                    for j in 0..p {
                        assert!((x_sc[j] - beta[j]).abs() <= 1e-12);
                    }
                }
            }
        }
    }
}
