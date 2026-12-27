//! Blocked (`dgebrd` + `dlabrd`) and unblocked (`dgebd2`) Golub–Kahan Householder upper
//! bidiagonalization $U_B^\top A V_B = B$ for $m \ge n$, blocked compact-WY QR pre-reduction for
//! tall-skinny inputs ($m \ge 1.6 n$), and backward compact-WY (`dorgbr`) accumulation of thin
//! $U_B \in \mathbb{R}^{m \times n}$ and $V_B \in \mathbb{R}^{n \times n}$.

use crate::spectral::checked_reflector;
use crate::symeig::tridiag::{build_panel_wy_t, ger_panel_col_major, sbr_gemm_with_frame};
use linearspan_blas::blas1::{transpose_tile_col_to_row, with_fma};
use linearspan_blas::blas3::{gemm_into_with_frame, gemm_workspace_bytes};
use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    blas2::gemv_panel_into, build_block_householder_t, ger_into, householder_reflector, scal,
};
use linearspan_core::{
    Error, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame, two_prod, two_sum,
};

/// Panel block size for `dgebrd`/`dlabrd` blocked Golub–Kahan bidiagonalization and `dorgbr`
/// compact-WY accumulation.
#[cfg(not(miri))]
pub(crate) const BIDIAG_NB: usize = 32;
#[cfg(miri)]
pub(crate) const BIDIAG_NB: usize = 16;

// Near the end of DGEBRD the trailing matrix fits in cache. The extra
// passes in DGEBD2 cost less than building and correcting both panel
// products. Keep the crossover independent of the thread budget.
pub(super) const UNBLOCKED_COLS: usize = 128;
const _: () = assert!(UNBLOCKED_COLS > BIDIAG_NB);

/// Partition the long output vectors of the blocked reduction.
pub(super) const PAR_GEMV_MIN: usize = 256;

/// Maximum panel block size for tall-skinny compact-WY QR pre-reduction (`m >= 1.6 * n`).
#[cfg(not(miri))]
pub(crate) const SVD_QR_NB: usize = 48;
#[cfg(miri)]
pub(crate) const SVD_QR_NB: usize = 16;

/// Smooth portable compact-WY block width for tall-skinny QR pre-reduction (`m >= 1.6 * n`).
/// Balances O(m n nb) panel/T-build Level-2 cost against O(m n^2 / nb) trailing-update passes,
/// quantized to 8-wide SIMD microkernel strips without a cliff at `SVD_QR_NB`.
#[inline]
pub(super) const fn svd_qr_nb(n: usize) -> usize {
    #[cfg(miri)]
    {
        if n < SVD_QR_NB { n } else { SVD_QR_NB }
    }
    #[cfg(not(miri))]
    {
        let cap = if n <= 80 {
            16
        } else if n <= 288 {
            24
        } else {
            SVD_QR_NB
        };
        if n < cap { n } else { cap }
    }
}

// Reverse DORG2R. Each column starts with the reflector below its
// diagonal. Later reflectors leave e_j unchanged, so H_j e_j can be
// written directly once H_j has updated all columns to its right.
#[inline(always)]
fn expand_basis(data: &mut [f64], m: usize, tau: &[f64], offset: usize) -> Result<()> {
    for (j, &t) in tau.iter().enumerate().rev() {
        let i = j + offset;
        let (pivot, trailing) = data[i * m..].split_at_mut(m);
        pivot[..i].fill(0.);
        pivot[i] = 1. - t;
        if t != 0. {
            let tail = &mut pivot[i + 1..];
            for col in trailing.chunks_exact_mut(m) {
                crate::qr_small::apply_short(t, tail, &mut col[i..])?;
            }
            for x in tail {
                *x *= -t;
            }
        } else {
            pivot[i + 1..].fill(0.);
        }
    }
    Ok(())
}

// For an ordinary nonzero input, use a nonzero pivot and test every
// two-by-two minor through it. A nonzero product lies in [2^-400,2^400),
// so the FMA residual is exact, including its lowest possible bit at
// 2^-504. Checking both parts distinguishes rounded-product collisions.
#[inline(always)]
fn outer_pivot(data: &[f64], m: usize) -> Option<usize> {
    let pivot = data.iter().position(|&x| x != 0.)?;
    let r = pivot % m;
    let base = pivot - r;
    let reference = &data[base..base + m];
    let p = reference[r];
    // For a generic dense matrix one rounded mismatch normally
    // rules out rank one before examining the complete column.
    let probe = usize::from(r == 0);
    for col in data[base + m..].chunks_exact(m) {
        let t = col[r];
        if col[probe] * p != reference[probe] * t {
            return None;
        }
        if !col.iter().zip(reference).fold(true, |ok, (&x, &y)| {
            let (a, b) = two_prod(x, p);
            let (c, d) = two_prod(y, t);
            ok & (a == c) & (b == d)
        }) {
            return None;
        }
    }
    Some(pivot)
}

// A pivot row and column each have at most 64 entries of magnitude
// below 2^200 and at least one of magnitude >= 2^-200. Keep both
// rounding errors from each square and addition. A Newton correction
// to 1/sqrt(s) supplies the low part needed for a common normalization.
#[inline(always)]
fn outer_inverse_norm(values: &[f64]) -> (f64, f64) {
    let mut sum = 0.;
    let mut error = 0.;
    for &x in values {
        let (square, residual) = two_prod(x, x);
        let (next, carry) = two_sum(sum, square);
        sum = next;
        error += residual + carry;
    }
    let inv = sum.sqrt().recip();
    let (a, b) = two_prod(sum, inv);
    let delta = (-a).mul_add(inv, 1.) - (b + error * inv) * inv;
    (inv, 0.5 * inv * delta)
}

// If the correction ends too close to a rounding midpoint, compare
// the Frobenius norm to that midpoint exactly before changing the input.
// Each nonzero product is a multiple of 2^-506, and the sum
// is bounded by 2^416, so the sign survives the final rounding.
#[cold]
fn outer_midpoint(data: &[f64], x: f64, y: f64) -> Result<f64> {
    let squares = data.iter().map(|&v| [4., v, v]);
    let mid = [[-1., x, x], [-2., x, y], [-1., y, y]];
    let diff = linearspan_core::exact::sum_triple_products(squares.chain(mid))?;
    let use_y = if diff == 0. {
        x.to_bits() & 1 != 0
    } else {
        (diff > 0.) == (y > x)
    };
    Ok(if use_y { y } else { x })
}

// Given a unit vector w in the first column, the complement is
// H[:,1..] for H = I - (w + s e0)(w + s e0)^T / (1 + |w0|),
// s = sign(w0). This avoids both subtraction at the pole and a
// dot product per column. Normalize w directly even for tiny w0.
#[inline(always)]
fn outer_basis(data: &mut [f64], m: usize, (hi, lo): (f64, f64)) {
    let (w, rest) = data.split_at_mut(m);
    for x in &mut *w {
        let (a, b) = two_prod(*x, hi);
        *x = a + x.mul_add(lo, b);
    }
    let sign = -1.0_f64.copysign(w[0]);
    let scale = -(1. + w[0].abs()).recip();
    for (j, col) in rest.chunks_exact_mut(m).enumerate() {
        let z = w[j + 1];
        col[0] = sign * z;
        let coeff = scale * z;
        for (a, &b) in col[1..].iter_mut().zip(&w[1..]) {
            *a = coeff * b;
        }
        // At most one tail component can be this large. Compute
        // 1 - w_j²/(1+|w0|) without cancellation near a coordinate axis.
        if z.abs() > 0.75 {
            let rest = w[1..j + 1].iter().chain(&w[j + 2..]);
            let sq = rest.fold(0., |sum, &x| x.mul_add(x, sum));
            col[j + 1] = (-scale).mul_add(sq, w[0].abs());
        } else {
            col[j + 1] += 1.;
        }
    }
}

// Keep the completed rank-one factorization outside the general
// reduction loop so its temporaries do not extend the panel state.
#[inline(never)]
fn factor_outer(u: &mut [f64], v: &mut [f64], d: &mut [f64], m: usize, index: usize) -> Result<()> {
    let n = d.len();
    linearspan_blas::blas1::with_fma(
        #[inline(always)]
        move || {
            // A = c r^T / p. Include the sign of p in the right
            // singular vector, and keep all other roots exactly zero.
            let pivot = u[index];
            let i = index % m;
            for (dst, col) in v[..n].iter_mut().zip(u.chunks_exact(m)) {
                *dst = col[i];
            }
            let start = index - i;
            let (cu, du) = outer_inverse_norm(&u[start..start + m]);
            let (cv, dv) = outer_inverse_norm(&v[..n]);
            // sigma = 1 / (|p| cu cv). Account for both product
            // residuals and the rounding of the final reciprocal.
            let (prod, tail) = two_prod(cu, cv);
            let (den, rem) = two_prod(prod, pivot.abs());
            let low = rem + pivot.abs() * (tail + cu * dv + du * cv);
            let seed = den.recip();
            let step = (-den).mul_add(seed, 1.) - low * seed;
            let (mut sigma, residual) = two_sum(seed, seed * step);
            if !(sigma > 0. && sigma.is_finite()) {
                return Err(Error::NumericalInstability {
                    detail: "invalid singular value for an outer product".to_owned(),
                });
            }
            // For u = EPSILON/2 and n <= 64 the sum of square and
            // addition residuals is bounded by 66u times the total.
            // Their accumulation costs < 5000u². The two reciprocal
            // roots start within 36u and the final reciprocal within
            // 80u. Allow 2^20 u² for all three Newton remainders,
            // rounded corrections and omitted low-part products.
            let guard = sigma * (262144. * f64::EPSILON * f64::EPSILON);
            let adjacent = if residual < 0. {
                sigma.next_down()
            } else {
                sigma.next_up()
            };
            if residual.abs() + guard >= 0.5 * (sigma - adjacent).abs() {
                sigma = outer_midpoint(u, sigma, adjacent)?;
            }
            if start != 0 {
                u.copy_within(start..start + m, 0);
            }
            outer_basis(u, m, (cu, du));
            let sign = 1.0_f64.copysign(pivot);
            outer_basis(v, n, (sign * cv, sign * dv));
            d[0] = sigma;
            d[1..].fill(0.);
            Ok(())
        },
    )
}

// For short matrices work directly in the two outputs. Store left and
// right reflectors in separate contiguous columns. No R, T or packed
// panel products are needed before bidiagonal QR iteration.
// Return true if an exact rank-one SVD is already complete.
pub(super) fn reduce_short(
    mut left: MatMut<'_, f64>,
    mut right: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    ordinary: bool,
) -> Result<bool> {
    use crate::qr_small::{SHORT_ROWS, apply_short, short_reflector};
    let (m, n) = (left.nrows(), left.ncols());
    let packed = || Error::InvalidInput {
        detail: "short SVD requires column-major bases".to_owned(),
    };
    let u = left.try_as_col_major_slice_mut().ok_or_else(packed)?;
    let v = right.try_as_col_major_slice_mut().ok_or_else(packed)?;
    linearspan_blas::blas1::with_fma(
        #[inline(always)]
        move || {
            if ordinary
                && n > 1
                && let Some(index) = outer_pivot(u, m)
            {
                factor_outer(u, v, d, m, index)?;
                return Ok(true);
            }
            let mut tau_u = [0.; SHORT_ROWS];
            let mut tau_v = [0.; SHORT_ROWS];
            let mut work = [0.; SHORT_ROWS];
            let mut trailing = &mut *u;
            // Right reflectors start at row one. The first and last
            // columns have no reflector of their own.
            v[..n].fill(0.);
            v[0] = 1.;
            v[n * (n - 1)..].fill(0.);
            v[n * n - 1] = 1.;
            for j in 0..n {
                let (pivot, rest) = trailing.split_at_mut(m);
                trailing = rest;
                let (beta, tau) = checked_reflector(short_reflector(&mut pivot[j..]))?;
                d[j] = beta;
                tau_u[j] = tau;
                if j + 1 == n {
                    break;
                }
                let row = &mut v[(j + 1) * n + j + 1..(j + 2) * n];
                for (col, r) in trailing.chunks_exact_mut(m).zip(&mut *row) {
                    if tau != 0. {
                        apply_short(tau, &pivot[j + 1..], &mut col[j..])?;
                    }
                    *r = col[j];
                }
                if j + 2 == n {
                    // Restore the identity column after gathering the last edge.
                    e[j] = row[0];
                    row[0] = 1.;
                    continue;
                }
                let (beta, tau) = checked_reflector(short_reflector(row))?;
                e[j] = beta;
                tau_v[j] = tau;
                if tau == 0. {
                    continue;
                }
                row[0] = 1.;
                // First w = A v, then A -= tau w v^T in column order.
                let w = &mut work[..m - j - 1];
                w.copy_from_slice(&trailing[j + 1..m]);
                for (col, &x) in trailing[m..].chunks_exact(m).zip(&row[1..]) {
                    if x != 0. {
                        for (a, &z) in w.iter_mut().zip(&col[j + 1..]) {
                            *a = x.mul_add(z, *a);
                        }
                    }
                }
                for (col, &x) in trailing.chunks_exact_mut(m).zip(row.iter()) {
                    let c = -tau * x;
                    if c != 0. {
                        for (a, &z) in col[j + 1..].iter_mut().zip(&*w) {
                            *a = c.mul_add(z, *a);
                        }
                    }
                }
            }
            expand_basis(u, m, &tau_u[..n], 0)?;
            expand_basis(v, n, &tau_v[..n.saturating_sub(2)], 1)?;
            Ok(false)
        },
    )
}

/// Unblocked Golub–Kahan upper bidiagonalization (`LAPACK dgebd2`) on a column-major $m \times n$
/// ($m \ge n$) submatrix `a`.
pub(crate) fn bidiag_unblocked_col_major(
    mut a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    tau_u: &mut [f64],
    tau_v: &mut [f64],
    work: &mut [f64],
    row_buf: &mut [f64],
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if n == 0 {
        return Ok(());
    }

    for j in 0..n {
        // 1. Left Householder reflector H_j annihilating `a[(j + 1)..m, j]`.
        let (d_j, tu_j) = {
            let mut col_j = a.reborrow_mut().col_mut(j)?;
            let col_slice =
                col_j
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "bidiag_unblocked_col_major requires column-major storage"
                            .to_owned(),
                    })?;
            checked_reflector(householder_reflector(&mut col_slice[j..m]))?
        };
        d[j] = d_j;
        tau_u[j] = tu_j;

        if tu_j != 0.0 && j + 1 < n {
            let (left_cols, right_cols) = a.reborrow_mut().split_at_col_mut(j + 1)?;
            let u_col = left_cols.as_ref().col(j)?;
            let u_full = u_col
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "bidiag_unblocked_col_major requires column-major storage".to_owned(),
                })?;
            let u_vec = &u_full[j..m];
            let mut a_trail = right_cols.subrows_mut(j, m - j)?;
            let w = &mut work[..n - j - 1];
            gemv_panel_into(0.0, w, 1.0, a_trail.as_ref().transpose(), u_vec)?;
            ger_into(-tu_j, u_vec, w, a_trail.reborrow_mut())?;
        }

        // 2. Right Householder reflector G_j annihilating `a[j, (j + 2)..n]` (when j + 2 < n).
        if j + 1 < n {
            if j + 2 == n {
                e[j] = a[(j, j + 1)];
            } else {
                let rlen = n - j - 1;
                let rslice = &mut row_buf[..rlen];
                for (off, slot) in rslice.iter_mut().enumerate() {
                    *slot = a[(j, j + 1 + off)];
                }
                let (e_j, tv_j) = checked_reflector(householder_reflector(rslice))?;
                e[j] = e_j;
                tau_v[j] = tv_j;

                for (off, &val) in rslice.iter().enumerate() {
                    a[(j, j + 1 + off)] = val;
                }

                if tv_j != 0.0 && j + 1 < m {
                    let mut a_bot_right =
                        a.reborrow_mut()
                            .submatrix_mut(j + 1, j + 1, m - j - 1, rlen)?;
                    let w = &mut work[..m - j - 1];
                    gemv_panel_into(0.0, w, 1.0, a_bot_right.as_ref(), rslice)?;
                    ger_into(-tv_j, w, rslice, a_bot_right.reborrow_mut())?;
                }
            }
        }
    }

    Ok(())
}

/// Compute `y_sub = m_rect^T * v_l` across contiguous column slabs, optionally overlapping
/// `zv = v_prev^T * v_l` and `zx = x_prev^T * v_l` on workers inside the same pool launch.
/// Each output entry is an independent column dot product (`0`-ULP `1T == NT`).
#[allow(
    clippy::too_many_arguments,
    reason = "Overlapped dlabrd left-panel product accepts disjoint output slices."
)]
fn dlabrd_y_product(
    par: Par,
    y_sub: &mut [f64],
    m_rect: MatRef<'_, f64>,
    v_l: &[f64],
    v_prev: Option<(MatRef<'_, f64>, &mut [f64])>,
    x_prev: Option<(MatRef<'_, f64>, &mut [f64])>,
) -> Result<()> {
    let rlen = y_sub.len();
    if rlen < PAR_GEMV_MIN || !cfg!(feature = "rayon") || par.partition_budget() < 2 {
        gemv_panel_into(0.0, y_sub, 1.0, m_rect.transpose(), v_l)?;
        if let Some((vp, zv)) = v_prev {
            gemv_panel_into(0.0, zv, 1.0, vp.transpose(), v_l)?;
        }
        if let Some((xp, zx)) = x_prev {
            gemv_panel_into(0.0, zx, 1.0, xp.transpose(), v_l)?;
        }
        return Ok(());
    }
    let c1 = (rlen / 4).next_multiple_of(8).min(rlen);
    let c2 = (rlen / 2).next_multiple_of(8).min(rlen);
    let c3 = (3 * rlen / 4).next_multiple_of(8).min(rlen);
    let (y0, rest) = y_sub.split_at_mut(c1);
    let (y1, rest) = rest.split_at_mut(c2 - c1);
    let (y2, y3) = rest.split_at_mut(c3 - c2);
    let mut jobs = [
        (0, y0, None),
        (c1, y1, v_prev),
        (c2, y2, x_prev),
        (c3, y3, None),
    ];
    crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
        for (start, chunk, proj) in group {
            if !chunk.is_empty() {
                gemv_panel_into(
                    0.0,
                    chunk,
                    1.0,
                    m_rect.subcols(*start, chunk.len())?.transpose(),
                    v_l,
                )?;
            }
            if let Some((cols, dots)) = proj
                && !dots.is_empty()
            {
                gemv_panel_into(0.0, dots, 1.0, cols.transpose(), v_l)?;
            }
        }
        Ok(())
    })
}

/// Compute `x_sub = m_sub * rslice` over contiguous column blocks with a fixed 4-way
/// reduction tree (`0`-ULP identical between `Par::Seq` and `Par::Threads(t)`), overlapping
/// `zy = y_inc^T * rslice` and `zu = u_prev_t * rslice` onto workers inside the same launch.
#[allow(
    clippy::too_many_arguments,
    reason = "Overlapped dlabrd right-panel product accepts disjoint output slices and scratch."
)]
fn dlabrd_x_product(
    par: Par,
    x_sub: &mut [f64],
    m_sub: MatRef<'_, f64>,
    rslice: &[f64],
    scratch: &mut [f64],
    y_proj: (MatRef<'_, f64>, &mut [f64]),
    u_proj: Option<(MatRef<'_, f64>, &mut [f64])>,
) -> Result<()> {
    let h = x_sub.len();
    let rlen = rslice.len();
    if rlen < PAR_GEMV_MIN {
        gemv_panel_into(0.0, x_sub, 1.0, m_sub, rslice)?;
        gemv_panel_into(0.0, y_proj.1, 1.0, y_proj.0, rslice)?;
        if let Some((up, zu)) = u_proj {
            gemv_panel_into(0.0, zu, 1.0, up, rslice)?;
        }
        return Ok(());
    }
    let c1 = (rlen / 4).next_multiple_of(4).min(rlen);
    let c2 = (rlen / 2).next_multiple_of(4).min(rlen);
    let c3 = (3 * rlen / 4).next_multiple_of(4).min(rlen);
    let (t1, rest) = scratch.split_at_mut(h);
    let (t2, rest) = rest.split_at_mut(h);
    let t3 = &mut rest[..h];
    let mut jobs = [
        (0, c1, x_sub, None),
        (c1, c2, t1, Some(y_proj)),
        (c2, c3, t2, u_proj),
        (c3, rlen, t3, None),
    ];
    crate::spectral::parallel_segments(par, &mut jobs, 2, |_, group| {
        for (start, end, out, proj) in group {
            let width = *end - *start;
            if width > 0 {
                gemv_panel_into(
                    0.0,
                    out,
                    1.0,
                    m_sub.subcols(*start, width)?,
                    &rslice[*start..*end],
                )?;
            } else {
                out.fill(0.0);
            }
            if let Some((mat, dots)) = proj
                && !dots.is_empty()
            {
                gemv_panel_into(0.0, dots, 1.0, *mat, rslice)?;
            }
        }
        Ok(())
    })?;
    let [(_, _, out, _), (_, _, p1, _), (_, _, p2, _), (_, _, p3, _)] = jobs;
    for (dst, ((&a, &b), &c)) in out.iter_mut().zip(p1.iter().zip(p2.iter()).zip(p3.iter())) {
        *dst = (*dst + a) + (b + c);
    }
    Ok(())
}

/// Reduce a panel of `nb` rows and columns of an $m_r \times n_c$ ($m_r \ge n_c \ge \text{nb} + 2$)
/// column-major matrix `m_mat` to upper bidiagonal form (`LAPACK dlabrd`).
#[allow(
    clippy::too_many_arguments,
    reason = "Internal LAPACK dlabrd panel kernel passes pre-sliced views directly."
)]
fn reduce_panel_dlabrd(
    par: Par,
    mut m_mat: MatMut<'_, f64>,
    nb: usize,
    mut x_mat: MatMut<'_, f64>,
    mut y_mat: MatMut<'_, f64>,
    mut right: MatMut<'_, f64>,
    d_panel: &mut [f64],
    e_panel: &mut [f64],
    tau_u_panel: &mut [f64],
    tau_v_panel: &mut [f64],
    z_buf: &mut [f64],
    row_buf: &mut [f64],
    scratch: &mut [f64],
) -> Result<()> {
    let mr = m_mat.nrows();
    let nc = m_mat.ncols();
    let mut z_aux = [0.0_f64; BIDIAG_NB + 1];
    // Later products consume only rows strictly below the panel
    // diagonal. Active reflectors overwrite these with beta = 0.

    for l in 0..nb {
        if l > 0 {
            for p in 0..l {
                z_buf[p] = y_mat[(l, p)];
            }
            {
                let (v_prev_cols, right_cols) = m_mat.reborrow_mut().split_at_col_mut(l)?;
                let v_prev = v_prev_cols.as_ref().submatrix(l, 0, mr - l, l)?;
                let mut col_l = right_cols.col_mut(0)?;
                let col_slice =
                    col_l
                        .try_as_col_major_slice_mut()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "reduce_panel_dlabrd requires column-major storage".to_owned(),
                        })?;
                gemv_panel_into(1.0, &mut col_slice[l..mr], -1.0, v_prev, &z_buf[..l])?;
            }

            for p in 0..l {
                z_buf[p] = right[(p, l)];
            }
            {
                let x_prev = x_mat.as_ref().submatrix(l, 0, mr - l, l)?;
                let mut col_l = m_mat.reborrow_mut().col_mut(l)?;
                let col_slice =
                    col_l
                        .try_as_col_major_slice_mut()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "reduce_panel_dlabrd requires column-major storage".to_owned(),
                        })?;
                gemv_panel_into(1.0, &mut col_slice[l..mr], -1.0, x_prev, &z_buf[..l])?;
            }
        }

        let (d_val, tu_val) = {
            let mut col_l = m_mat.reborrow_mut().col_mut(l)?;
            let col_slice =
                col_l
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "reduce_panel_dlabrd requires column-major storage".to_owned(),
                    })?;
            checked_reflector(householder_reflector(&mut col_slice[l..mr]))?
        };
        d_panel[l] = d_val;
        tau_u_panel[l] = tu_val;

        if tu_val != 0.0 {
            let m_ref = m_mat.as_ref();
            let v_col = m_ref.col(l)?;
            let v_full = v_col
                .try_as_col_major_slice()
                .ok_or_else(|| Error::InvalidInput {
                    detail: "reduce_panel_dlabrd requires column-major storage".to_owned(),
                })?;
            let v_l = &v_full[l..mr];

            let (y_prev_cols, y_right) = y_mat.reborrow_mut().split_at_col_mut(l)?;
            let mut y_col_l = y_right.col_mut(0)?;
            let y_col_slice =
                y_col_l
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "reduce_panel_dlabrd requires column-major Y workspace".to_owned(),
                    })?;
            let y_sub = &mut y_col_slice[l + 1..nc];

            let m_rect = m_ref.submatrix(l, l + 1, mr - l, nc - l - 1)?;
            let v_proj = if l > 0 {
                Some((m_ref.submatrix(l, 0, mr - l, l)?, &mut z_buf[..l]))
            } else {
                None
            };
            let x_proj = if l > 0 {
                Some((x_mat.as_ref().submatrix(l, 0, mr - l, l)?, &mut z_aux[..l]))
            } else {
                None
            };
            dlabrd_y_product(par, y_sub, m_rect, v_l, v_proj, x_proj)?;
            if !y_sub.iter().fold(true, |ok, x| ok & x.is_finite()) {
                return Err(Error::NumericalInstability {
                    detail: "bidiagonal left panel product lost range".to_owned(),
                });
            }

            if l > 0 {
                let y_prev = y_prev_cols.as_ref().submatrix(l + 1, 0, nc - l - 1, l)?;
                gemv_panel_into(1.0, y_sub, -1.0, y_prev, &z_buf[..l])?;

                let u_prev_t = right.as_ref().submatrix(0, l + 1, l, nc - l - 1)?;
                gemv_panel_into(1.0, y_sub, -1.0, u_prev_t.transpose(), &z_aux[..l])?;
            }

            scal(tu_val, y_sub);
        } else {
            y_mat
                .reborrow_mut()
                .col_mut(l)?
                .subrows_mut(l + 1, nc - l - 1)?
                .fill(0.0);
        }

        let rlen = nc - l - 1;
        let rslice = &mut row_buf[..rlen];
        for (off, slot) in rslice.iter_mut().enumerate() {
            *slot = m_mat[(l, l + 1 + off)];
        }
        for p in 0..=l {
            z_buf[p] = m_mat[(l, p)];
        }
        {
            let y_inc = y_mat.as_ref().submatrix(l + 1, 0, rlen, l + 1)?;
            gemv_panel_into(1.0, rslice, -1.0, y_inc, &z_buf[..=l])?;
        }
        if l > 0 {
            for p in 0..l {
                z_buf[p] = x_mat[(l, p)];
            }
            let u_prev_t = right.as_ref().submatrix(0, l + 1, l, rlen)?;
            gemv_panel_into(1.0, rslice, -1.0, u_prev_t.transpose(), &z_buf[..l])?;
        }

        let (e_val, tv_val) = checked_reflector(householder_reflector(rslice))?;
        e_panel[l] = e_val;
        tau_v_panel[l] = tv_val;
        for (off, &val) in rslice.iter().enumerate() {
            right[(l, l + 1 + off)] = val;
        }

        if tv_val != 0.0 {
            let m_ref = m_mat.as_ref();
            let (x_prev_cols, x_right) = x_mat.reborrow_mut().split_at_col_mut(l)?;
            let mut x_col_l = x_right.col_mut(0)?;
            let x_col_slice =
                x_col_l
                    .try_as_col_major_slice_mut()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "reduce_panel_dlabrd requires column-major X workspace".to_owned(),
                    })?;
            let x_sub = &mut x_col_slice[l + 1..mr];

            let m_sub = m_ref.submatrix(l + 1, l + 1, mr - l - 1, rlen)?;
            let y_inc = y_mat.as_ref().submatrix(l + 1, 0, rlen, l + 1)?;
            let u_proj = if l > 0 {
                let u_prev_t = right.as_ref().submatrix(0, l + 1, l, rlen)?;
                Some((u_prev_t, &mut z_aux[..l]))
            } else {
                None
            };
            dlabrd_x_product(
                par,
                x_sub,
                m_sub,
                rslice,
                scratch,
                (y_inc.transpose(), &mut z_buf[..=l]),
                u_proj,
            )?;
            if !x_sub.iter().fold(true, |ok, x| ok & x.is_finite()) {
                return Err(Error::NumericalInstability {
                    detail: "bidiagonal right panel product lost range".to_owned(),
                });
            }

            let v_inc = m_ref.submatrix(l + 1, 0, mr - l - 1, l + 1)?;
            gemv_panel_into(1.0, x_sub, -1.0, v_inc, &z_buf[..=l])?;

            if l > 0 {
                let x_prev = x_prev_cols.as_ref().submatrix(l + 1, 0, mr - l - 1, l)?;
                gemv_panel_into(1.0, x_sub, -1.0, x_prev, &z_aux[..l])?;
            }

            scal(tv_val, x_sub);
        } else {
            x_mat
                .reborrow_mut()
                .col_mut(l)?
                .subrows_mut(l + 1, mr - l - 1)?
                .fill(0.0);
        }
    }
    // Restore the row reflectors once, in contiguous column slices. Within
    // the panel only earlier rows of right were live, never its lower triangle.
    for c in 1..nc {
        let height = nb.min(c);
        m_mat
            .reborrow_mut()
            .submatrix_mut(0, c, height, 1)?
            .copy_from(right.as_ref().submatrix(0, c, height, 1)?)?;
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct PanelScratch {
    work_buf: Vec<f64>,
    row_buf: Vec<f64>,
}

impl PanelScratch {
    // Once reduction finishes, both vectors have room for an
    // independent copy of the bidiagonal (m >= n).
    pub(super) fn save_bidiagonal(&mut self, d: &[f64], e: &[f64]) -> (&[f64], &[f64]) {
        let diag = &mut self.work_buf[..d.len()];
        let edge = &mut self.row_buf[..e.len()];
        diag.copy_from_slice(d);
        edge.copy_from_slice(e);
        (diag, edge)
    }

    pub(super) fn prepare(&mut self, m: usize, n: usize) -> Result<()> {
        use crate::reuse::resize;
        resize(&mut self.work_buf, m, 0.0)?;
        resize(&mut self.row_buf, n, 0.0)?;
        Ok(())
    }
}

/// Workspace bytes required by [`bidiag_reduce_in_place`] for an `m x n` ($m \ge n$) matrix.
pub(super) fn bidiag_workspace_bytes(m: usize, n: usize, par: Par) -> Result<usize> {
    if n <= UNBLOCKED_COLS {
        return Ok(0);
    }
    let overflow = || Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    };
    let nb = BIDIAG_NB;
    let vx_bytes = Workspace::bytes_for::<f64>(m.checked_mul(2 * nb).ok_or_else(overflow)?)?;
    let y_bytes = Workspace::bytes_for::<f64>(n.checked_mul(nb).ok_or_else(overflow)?)?;
    let packed_bytes = Workspace::bytes_for::<f64>(nb.checked_mul(n).ok_or_else(overflow)?)?;
    let dlabrd_bytes = if n > PAR_GEMV_MIN {
        Workspace::bytes_for::<f64>(m.checked_mul(3).ok_or_else(overflow)?)?
    } else {
        0
    };
    let yu_bytes = Workspace::bytes_for::<f64>((2 * nb).checked_mul(n - nb).ok_or_else(overflow)?)?;
    let gemm_bytes = gemm_workspace_bytes(m - nb, n - nb, 2 * nb, par)?;
    let tail_bytes = dlabrd_bytes.max(yu_bytes.checked_add(gemm_bytes).ok_or_else(overflow)?);
    vx_bytes
        .checked_add(y_bytes)
        .and_then(|v| v.checked_add(packed_bytes))
        .and_then(|v| v.checked_add(tail_bytes))
        .ok_or_else(overflow)
}

/// Reduce a column-major matrix `a` ($m \times n$, $m \ge n \ge 1$) to upper bidiagonal form
/// $U_B^\top A V_B = B$ (`LAPACK dgebrd`) using blocked BLAS-3 panel reductions (`BIDIAG_NB`) while
/// `n - k0 > UNBLOCKED_COLS` and finishing via [`bidiag_unblocked_col_major`].
#[allow(
    clippy::too_many_arguments,
    reason = "Bidiagonal, two sets of reflectors, execution policy and separate panel storage."
)]
pub(super) fn bidiag_reduce_in_place(
    a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    tau_u: &mut [f64],
    tau_v: &mut [f64],
    par: Par,
    ws: &mut Workspace,
    panel: &mut PanelScratch,
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if n == 0 {
        return Ok(());
    }
    panel.prepare(m, n)?;
    let PanelScratch { work_buf, row_buf } = panel;
    let needed = bidiag_workspace_bytes(m, n, par)?;
    let frame = ws.try_scope(needed)?;
    bidiag_reduce_with_frame(a, d, e, tau_u, tau_v, work_buf, row_buf, par, frame)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Zero-allocation WorkspaceFrame bidiagonal reducer accepts pre-split scratch slices."
)]
fn bidiag_reduce_with_frame(
    mut a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    tau_u: &mut [f64],
    tau_v: &mut [f64],
    work_buf: &mut [f64],
    row_buf: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let m = a.nrows();
    let n = a.ncols();
    if n == 0 {
        return Ok(());
    }
    let mut z_buf = [0.0; BIDIAG_NB + 1];
    let mut k0 = 0_usize;
    if n > UNBLOCKED_COLS {
        let nb = BIDIAG_NB;
        let (vx_buf, frame) = frame.try_alloc::<f64>(m * 2 * nb)?;
        let (y_buf, frame) = frame.try_alloc::<f64>(n * nb)?;
        let (packed_buf, mut tail_frame) = frame.try_alloc::<f64>(nb * n)?;

        while n - k0 > UNBLOCKED_COLS {
            let mr = m - k0;
            let nc = n - k0;
            let rem_r = mr - nb;
            let rem_c = nc - nb;

            let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, mr, nc)?;
            let mut vx_mat =
                MatMut::from_col_major_slice_mut(&mut vx_buf[..mr * 2 * nb], mr, 2 * nb)?;
            let (mut v_store_sub, mut x_mat) = vx_mat.reborrow_mut().split_at_col_mut(nb)?;
            let mut y_mat = MatMut::from_col_major_slice_mut(&mut y_buf[..nc * nb], nc, nb)?;
            // GEMVs repeatedly consume these rows. Use stride nb instead of m.
            let mut packed = MatMut::from_col_major_slice_mut(&mut packed_buf[..nb * nc], nb, nc)?;

            {
                let scratch = if nc > PAR_GEMV_MIN {
                    tail_frame.reborrow().try_alloc::<f64>(3 * mr)?.0
                } else {
                    &mut []
                };
                reduce_panel_dlabrd(
                    par,
                    sub.reborrow_mut(),
                    nb,
                    x_mat.reborrow_mut(),
                    y_mat.reborrow_mut(),
                    packed.reborrow_mut(),
                    &mut d[k0..k0 + nb],
                    &mut e[k0..k0 + nb],
                    &mut tau_u[k0..k0 + nb],
                    &mut tau_v[k0..k0 + nb],
                    &mut z_buf[..=nb],
                    &mut row_buf[..nc],
                    scratch,
                )?;
            }

            // Fuse `m_trail -= v_trail * y_trail^T + x_trail * u_trail_t` into one BLAS-3 GEMM
            // of depth `2 * nb`, halving load/store traffic on `m_trail`.
            let (left_panel, right_panel) = sub.split_at_col_mut(nb)?;
            let v_trail = left_panel.as_ref().subrows(nb, rem_r)?;
            v_store_sub
                .reborrow_mut()
                .subrows_mut(nb, rem_r)?
                .copy_from(v_trail)?;

            let (yu_cols, gemm_frame) = tail_frame.reborrow().try_alloc::<f64>(2 * nb * rem_c)?;
            let y_trail = y_mat.as_ref().subrows(nb, rem_c)?;
            for (c, col_dst) in yu_cols.chunks_exact_mut(2 * nb).enumerate() {
                let u_src = &packed_buf[(nb + c) * nb..(nb + c + 1) * nb];
                col_dst[nb..2 * nb].copy_from_slice(u_src);
            }
            if let Some((y_data, y_ld)) = y_trail.try_strided_col_major() {
                for p in 0..nb {
                    let y_col = &y_data[p * y_ld..p * y_ld + rem_c];
                    for (c, &val) in y_col.iter().enumerate() {
                        yu_cols[c * (2 * nb) + p] = val;
                    }
                }
            } else {
                for (c, col_dst) in yu_cols.chunks_exact_mut(2 * nb).enumerate() {
                    for (p, slot) in col_dst[..nb].iter_mut().enumerate() {
                        *slot = y_trail[(c, p)];
                    }
                }
            }

            let vx_trail = vx_mat.as_ref().subrows(nb, rem_r)?;
            let yu_trail = MatRef::from_col_major_slice(yu_cols, 2 * nb, rem_c)?;
            let m_trail = right_panel.subrows_mut(nb, rem_r)?;
            gemm_into_with_frame(1.0, m_trail, -1.0, vx_trail, yu_trail, par, gemm_frame)?;

            k0 += nb;
        }
    }

    let rem_r = m - k0;
    let rem_c = n - k0;
    let a_rem = a.submatrix_mut(k0, k0, rem_r, rem_c)?;
    let e_rem = if k0 < n { &mut e[k0..n - 1] } else { &mut [] };
    let tv_rem = if k0 + 2 <= n {
        &mut tau_v[k0..n - 2]
    } else {
        &mut []
    };
    bidiag_unblocked_col_major(
        a_rem,
        &mut d[k0..n],
        e_rem,
        &mut tau_u[k0..n],
        tv_rem,
        &mut work_buf[..rem_r],
        &mut row_buf[..rem_c],
    )
}

/// Cache-tiled in-place mirror of the strict upper triangle (`r < c`) of `a[0..n, 0..n]`
/// onto its strict lower triangle (`r > c`) so right Householder reflectors become contiguous
/// column-major columns after left basis accumulation finishes.
pub(super) fn mirror_upper_to_lower_tiled(mut a: MatMut<'_, f64>, n: usize) -> Result<()> {
    const TILE: usize = 32;
    if n <= 1 {
        return Ok(());
    }
    let mut tile = [0.0_f64; TILE * TILE];
    for bj in (0..n).step_by(TILE) {
        let jw = (n - bj).min(TILE);
        for c in 0..jw {
            let col = bj + c;
            for r in (c + 1)..jw {
                let row = bj + r;
                a[(row, col)] = a[(col, row)];
            }
        }
        for bi in (bj + TILE..n).step_by(TILE) {
            let iw = (n - bi).min(TILE);
            for r in 0..iw {
                let src = a
                    .col_slice_mut(bj, bi + r, jw)
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "mirror_upper_to_lower_tiled requires column-major storage"
                            .to_owned(),
                    })?;
                for c in 0..jw {
                    tile[c * TILE + r] = src[c];
                }
            }
            for c in 0..jw {
                let dst = a
                    .col_slice_mut(bi, bj + c, iw)
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "mirror_upper_to_lower_tiled requires column-major storage"
                            .to_owned(),
                    })?;
                dst.copy_from_slice(&tile[c * TILE..c * TILE + iw]);
            }
        }
    }
    Ok(())
}

/// Accumulate thin left bidiagonal basis $U_B = H_0 \cdots H_{n-1} [I_n; 0] \in \mathbb{R}^{m \times n}$
/// and right bidiagonal basis $V_B = G_0 \cdots G_{n-3} = \operatorname{diag}(1, Q_V) \in \mathbb{R}^{n \times n}$
/// via backward BLAS-3 compact-WY block application (`LAPACK dorgbr`).
/// When `reduced` is set, apply the reflectors to every column of the
/// existing bidiagonal singular vectors. Otherwise start from the identity.
///
/// Mirrors the strict upper triangle of `a_factors[0..n, 0..n]` into its lower triangle after
/// applying `U_B` so `V_B` consumes contiguous column-major reflectors.
#[allow(
    clippy::too_many_arguments,
    reason = "The left and right reflectors, outputs and execution policy are distinct borrows."
)]
pub(crate) fn accumulate_bidiag_uv(
    mut a_factors: MatMut<'_, f64>,
    tau_u: &[f64],
    tau_v: &[f64],
    mut u_out: MatMut<'_, f64>,
    mut v_out: MatMut<'_, f64>,
    reduced: bool,
    par: Par,
    ws: &mut Workspace,
    scratch: &mut crate::spectral::WyScratch,
) -> Result<()> {
    let m = a_factors.nrows();
    let n = a_factors.ncols();
    if !reduced {
        u_out.fill(0.0);
        v_out.fill(0.0);
        for i in 0..n {
            u_out[(i, i)] = 1.0;
            v_out[(i, i)] = 1.0;
        }
    }

    if reduced && crate::spectral::slab_wy(n, par) {
        scratch.apply(a_factors.as_ref(), tau_u, u_out, BIDIAG_NB, par, ws)?;
        if n > 2 {
            mirror_upper_to_lower_tiled(a_factors.reborrow_mut(), n)?;
            scratch.apply(
                a_factors.as_ref().submatrix(1, 0, n - 1, n - 2)?,
                tau_v,
                v_out.subrows_mut(1, n - 1)?,
                BIDIAG_NB,
                par,
                ws,
            )?;
        }
        return Ok(());
    }
    let mut t_buf = [0.0_f64; BIDIAG_NB * BIDIAG_NB];

    let num_u_blocks = n.div_ceil(BIDIAG_NB);
    for blk_idx in (0..num_u_blocks).rev() {
        let b0 = blk_idx * BIDIAG_NB;
        let kb = (n - b0).min(BIDIAG_NB);
        let v_blk = a_factors.as_ref().submatrix(b0, b0, m - b0, kb)?;
        let mut t_mat = MatMut::from_col_major_slice_mut(&mut t_buf[..kb * kb], kb, kb)?;
        build_block_householder_t(v_blk, &tau_u[b0..b0 + kb], t_mat.reborrow_mut(), ws)?;
        let u_sub = u_out.reborrow_mut().submatrix_mut(
            b0,
            if reduced { 0 } else { b0 },
            m - b0,
            if reduced { n } else { n - b0 },
        )?;
        apply_block_householder_left_in_place(v_blk, t_mat.as_ref(), u_sub, par, ws)?;
    }

    if n > 2 {
        mirror_upper_to_lower_tiled(a_factors.reborrow_mut(), n)?;
        let k_v = n - 2;
        let sub_dim = n - 1;
        let v_factors = a_factors.as_ref();
        let num_v_blocks = k_v.div_ceil(BIDIAG_NB);
        for blk_idx in (0..num_v_blocks).rev() {
            let b0 = blk_idx * BIDIAG_NB;
            let kb = (k_v - b0).min(BIDIAG_NB);
            let rows = sub_dim - b0;

            let v_blk = v_factors.submatrix(1 + b0, b0, rows, kb)?;
            let mut t_mat = MatMut::from_col_major_slice_mut(&mut t_buf[..kb * kb], kb, kb)?;
            build_block_householder_t(v_blk, &tau_v[b0..b0 + kb], t_mat.reborrow_mut(), ws)?;
            let v_sub = v_out.reborrow_mut().submatrix_mut(
                1 + b0,
                if reduced { 0 } else { 1 + b0 },
                rows,
                if reduced { n } else { rows },
            )?;
            apply_block_householder_left_in_place(v_blk, t_mat.as_ref(), v_sub, par, ws)?;
        }
    }

    Ok(())
}

/// Blocked compact-WY QR pre-reduction for tall-skinny matrices ($m \ge 1.6 n$).
pub(crate) fn blocked_qr_prereduce(
    mut qr: MatMut<'_, f64>,
    mut t_factors: MatMut<'_, f64>,
    taus: &mut [f64],
    mut r_out: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let m = qr.nrows();
    let n = qr.ncols();
    let nb = t_factors.nrows().clamp(1, SVD_QR_NB);
    const GROUP: usize = 8;
    let mut work = [0.0_f64; GROUP];

    let mut b0 = 0_usize;
    while b0 < n {
        let kb = (n - b0).min(nb);

        for j_loc in 0..kb {
            let j = b0 + j_loc;
            let (beta, tau) = {
                let mut col_j = qr.reborrow_mut().col_mut(j)?;
                let col_slice =
                    col_j
                        .try_as_col_major_slice_mut()
                        .ok_or_else(|| Error::InvalidInput {
                            detail: "blocked_qr_prereduce requires column-major storage".to_owned(),
                        })?;
                checked_reflector(householder_reflector(&mut col_slice[j..m]))?
            };
            taus[j] = tau;

            if tau != 0.0 && j_loc + 1 < kb {
                let rem_panel = kb - j_loc - 1;
                let (left, mut right) = qr.reborrow_mut().split_at_col_mut(j + 1)?;
                let v_col = left.as_ref().col(j)?;
                let v_full = v_col
                    .try_as_col_major_slice()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "blocked_qr_prereduce requires column-major storage".to_owned(),
                    })?;
                let v_vec = &v_full[j..m];
                for c in (0..rem_panel).step_by(GROUP) {
                    let size = GROUP.min(rem_panel - c);
                    let mut panel_rem = right.reborrow_mut().submatrix_mut(j, c, m - j, size)?;
                    let w = &mut work[..size];
                    gemv_panel_into(0.0, w, 1.0, panel_rem.as_ref().transpose(), v_vec)?;
                    ger_into(-tau, v_vec, w, panel_rem.reborrow_mut())?;
                }
            }

            qr[(j, j)] = beta;
        }

        let (panel_cols, trail_cols) = qr.reborrow_mut().split_at_col_mut(b0 + kb)?;
        let v_blk = panel_cols.as_ref().submatrix(b0, b0, m - b0, kb)?;
        let mut t_blk = t_factors.reborrow_mut().submatrix_mut(0, b0, kb, kb)?;
        build_block_householder_t(v_blk, &taus[b0..b0 + kb], t_blk.reborrow_mut(), ws)?;

        let rem_cols = n - (b0 + kb);
        if rem_cols > 0 {
            let trail_sub = trail_cols.subrows_mut(b0, m - b0)?;
            apply_block_householder_transpose_left_in_place(
                v_blk,
                t_blk.as_ref(),
                trail_sub,
                par,
                ws,
            )?;
        }

        b0 += kb;
    }

    if let Some(src) = qr.as_ref().try_as_col_major_slice()
        && let Some(dst) = r_out.try_as_col_major_slice_mut()
    {
        for (j, (q_col, r_col)) in src.chunks_exact(m).zip(dst.chunks_exact_mut(n)).enumerate() {
            let upper = j + 1;
            r_col[..upper].copy_from_slice(&q_col[..upper]);
            r_col[upper..].fill(0.0);
        }
    } else {
        r_out.fill(0.0);
        for j in 0..n {
            for i in 0..=j {
                r_out[(i, j)] = qr[(i, j)];
            }
        }
    }
    Ok(())
}

/// Apply the final compact-WY block `Q_last = I - V T V^T` (`b0 + kb == n`) to `[U_R[b0..n, :]; 0]`.
/// Because the bottom `(m - n) x n` rows are identically zero on entry, this skips both the
/// zero-fill of `u_full[n..m, :]` and the `V_2^T * C_2` GEMM, writing `C_2 = -V_2 W` with `beta = 0`.
fn apply_last_qr_block_zero_tail(
    v: MatRef<'_, f64>,
    t: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    let (k, n, tail_rows) = (t.nrows(), c.ncols(), v.nrows() - t.nrows());
    let w_elems = k.checked_mul(n).ok_or_else(bidiag_alloc_overflow)?;
    let w_bytes = Workspace::bytes_for::<f64>(w_elems)?;
    let total = w_bytes
        .checked_mul(2)
        .and_then(|b| b.checked_add(gemm_workspace_bytes(tail_rows, n, k, par).ok()?))
        .ok_or_else(bidiag_alloc_overflow)?;
    let frame = ws.try_scope(total)?;
    let (w, frame) = frame.try_alloc::<f64>(w_elems)?;
    let (packed, mut gemm_frame) = frame.try_alloc::<f64>(w_elems)?;

    transpose_tile_col_to_row(
        c.as_ref().subrows(0, k)?,
        MatMut::from_row_major_slice_mut(w, k, n)?,
    )?;
    with_fma(
        #[inline(always)]
        || {
            // W <- V1^T C1 (C2 == 0), then W <- T W (T upper triangular).
            for r in 0..k {
                let (head, tail) = w.split_at_mut((r + 1) * n);
                let dst = &mut head[r * n..];
                for i in 0..(k - 1 - r) {
                    let coeff = v[(r + 1 + i, r)];
                    for (d, &s) in dst.iter_mut().zip(&tail[i * n..(i + 1) * n]) {
                        *d = coeff.mul_add(s, *d);
                    }
                }
            }
            let tmp = &mut packed[..n];
            for r in 0..k {
                tmp.fill(0.0);
                for p in 0..(k - r) {
                    let coeff = t[(r, r + p)];
                    for (d, &s) in tmp.iter_mut().zip(&w[(r + p) * n..(r + p + 1) * n]) {
                        *d = coeff.mul_add(s, *d);
                    }
                }
                w[r * n..(r + 1) * n].copy_from_slice(tmp);
            }
        },
    );
    if tail_rows > 0 {
        gemm_into_with_frame(
            0.0,
            c.reborrow_mut().subrows_mut(k, tail_rows)?,
            -1.0,
            v.subrows(k, tail_rows)?,
            MatRef::from_row_major_slice(w, k, n)?,
            par,
            gemm_frame.reborrow(),
        )?;
    }
    with_fma(
        #[inline(always)]
        || {
            for r in (0..k).rev() {
                let (head, tail) = w.split_at_mut(r * n);
                let dst = &mut tail[..n];
                for p in 0..r {
                    let coeff = v[(r, p)];
                    for (d, &s) in dst.iter_mut().zip(&head[p * n..(p + 1) * n]) {
                        *d = coeff.mul_add(s, *d);
                    }
                }
            }
        },
    );
    transpose_tile_col_to_row(
        MatRef::from_col_major_slice(w, n, k)?,
        MatMut::from_row_major_slice_mut(packed, n, k)?,
    )?;
    for (j, src) in packed.chunks_exact(k).enumerate() {
        if let Some(dst) = c.col_slice_mut(0, j, k) {
            for (out, &sum) in dst.iter_mut().zip(src) {
                *out -= sum;
            }
        } else {
            for (r, &sum) in src.iter().enumerate() {
                c[(r, j)] -= sum;
            }
        }
    }
    Ok(())
}

/// Multiply $U = Q_1 U_R \in \mathbb{R}^{m \times n}$ from a pre-reduced compact-WY QR
/// factorization (`qr`, `t_factors`) and $n \times n$ inner left singular vectors in the first rows of `u_full` in
/// $O(m n^2)$ BLAS-3 time without materializing $m \times m$ $Q$.
pub(crate) fn apply_qr_prereduce_q(
    qr: MatRef<'_, f64>,
    t_factors: MatRef<'_, f64>,
    mut u_full: MatMut<'_, f64>,
    par: Par,
    ws: &mut Workspace,
    scratch: &mut crate::spectral::WyScratch,
) -> Result<()> {
    let m = qr.nrows();
    let n = qr.ncols();
    let nb = t_factors.nrows().clamp(1, SVD_QR_NB);

    if crate::spectral::slab_wy(n, par) {
        u_full.reborrow_mut().subrows_mut(n, m - n)?.fill(0.0);
        return scratch.apply_precomputed(qr, t_factors, u_full, nb, par);
    }

    let num_blocks = n.div_ceil(nb);
    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * nb;
        let kb = (n - b0).min(nb);
        let v_blk = qr.submatrix(b0, b0, m - b0, kb)?;
        let t_blk = t_factors.submatrix(0, b0, kb, kb)?;
        let u_sub = u_full.reborrow_mut().subrows_mut(b0, m - b0)?;
        if blk_idx + 1 == num_blocks {
            apply_last_qr_block_zero_tail(v_blk, t_blk, u_sub, par, ws)?;
        } else {
            apply_block_householder_left_in_place(v_blk, t_blk, u_sub, par, ws)?;
        }
    }
    Ok(())
}

#[inline]
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
const fn bidiag_alloc_overflow() -> Error {
    Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    }
}

#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) fn qr_prereduce_frame_bytes(m: usize, n: usize, par: Par) -> Result<usize> {
    if n == 0 {
        return Ok(0);
    }
    let kb = svd_qr_nb(n);
    let w_bytes =
        Workspace::bytes_for::<f64>(kb.checked_mul(n).ok_or_else(bidiag_alloc_overflow)?)?
            .checked_mul(2)
            .ok_or_else(bidiag_alloc_overflow)?;
    let g1 = gemm_workspace_bytes(kb, n, m, par)?;
    let g2 = gemm_workspace_bytes(kb, n, kb, par)?;
    let g3 = gemm_workspace_bytes(m, n, kb, par)?;
    w_bytes
        .checked_add(g1.max(g2).max(g3))
        .ok_or_else(bidiag_alloc_overflow)
}

/// Frame-backed blocked tall-skinny QR pre-reduction ($m \ge 1.6 n$) writing the $n \times n$
/// upper-triangular factor $R$ into `r_out` without retaining $Q$ (`0` heap allocations).
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) fn qr_prereduce_values_only_with_frame(
    mut qr: MatMut<'_, f64>,
    mut r_out: MatMut<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, n) = qr.shape();
    let nb_max = svd_qr_nb(n);
    let (w1_buf, f1) = frame.try_alloc::<f64>(nb_max * n)?;
    let (w2_buf, mut gemm_frame) = f1.try_alloc::<f64>(nb_max * n)?;

    let mut panel_work = [0.0_f64; SVD_QR_NB];
    let mut taus_panel = [0.0_f64; SVD_QR_NB];
    let mut t_panel = [0.0_f64; SVD_QR_NB * SVD_QR_NB];
    r_out.fill(0.0);

    let mut b0 = 0_usize;
    while b0 < n {
        let kb = (n - b0).min(nb_max);
        let mr = m - b0;
        for j_loc in 0..kb {
            let j_glob = b0 + j_loc;
            for r in 0..b0 {
                r_out[(r, j_glob)] = qr[(r, j_glob)];
            }
        }
        {
            let mut p_mat = qr.reborrow_mut().submatrix_mut(b0, b0, mr, kb)?;
            for j_loc in 0..kb {
                let j_glob = b0 + j_loc;
                for i_loc in 0..j_loc {
                    r_out[(b0 + i_loc, j_glob)] = p_mat[(i_loc, j_loc)];
                    p_mat[(i_loc, j_loc)] = 0.0;
                }
                let (beta, tau) = {
                    let mut col_v = p_mat.reborrow_mut().col_mut(j_loc)?;
                    let col_s =
                        col_v
                            .try_as_col_major_slice_mut()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "qr_prereduce_values_only requires col-major scratch"
                                    .to_owned(),
                            })?;
                    checked_reflector(householder_reflector(&mut col_s[j_loc..mr]))?
                };
                r_out[(j_glob, j_glob)] = beta;
                taus_panel[j_loc] = tau;

                if tau != 0.0 && j_loc + 1 < kb {
                    let rem_p = kb - j_loc - 1;
                    let (left_p, right_p) = p_mat.reborrow_mut().split_at_col_mut(j_loc + 1)?;
                    let v_col = left_p.as_ref().col(j_loc)?;
                    let v_full =
                        v_col
                            .try_as_col_major_slice()
                            .ok_or_else(|| Error::InvalidInput {
                                detail: "qr_prereduce_values_only requires col-major scratch"
                                    .to_owned(),
                            })?;
                    let v_vec = &v_full[j_loc..mr];
                    let panel_rem = right_p.submatrix_mut(j_loc, 0, mr - j_loc, rem_p)?;
                    gemv_panel_into(
                        0.0,
                        &mut panel_work[..rem_p],
                        1.0,
                        panel_rem.as_ref().transpose(),
                        v_vec,
                    )?;
                    ger_panel_col_major(-tau, v_vec, &panel_work[..rem_p], panel_rem)?;
                }
            }
        }

        let c_next = b0 + kb;
        let rem_c = n - c_next;
        if rem_c > 0 {
            let (left_area, right_area) = qr.reborrow_mut().split_at_col_mut(c_next)?;
            let v_blk = left_area.as_ref().submatrix(b0, b0, mr, kb)?;
            build_panel_wy_t(v_blk, &taus_panel[..kb], &mut t_panel[..kb * kb])?;
            let trail = right_area.subrows_mut(b0, mr)?;
            let mut w_cm = MatMut::from_col_major_slice_mut(&mut w1_buf[..kb * rem_c], kb, rem_c)?;
            let mut uw_cm = MatMut::from_col_major_slice_mut(&mut w2_buf[..kb * rem_c], kb, rem_c)?;
            let t_ref = MatRef::from_col_major_slice(&t_panel[..kb * kb], kb, bk_len(kb))?;
            sbr_gemm_with_frame(
                0.0,
                w_cm.reborrow_mut(),
                1.0,
                v_blk.transpose(),
                trail.as_ref(),
                par,
                gemm_frame.reborrow(),
            )?;
            sbr_gemm_with_frame(
                0.0,
                uw_cm.reborrow_mut(),
                1.0,
                t_ref.transpose(),
                w_cm.as_ref(),
                par,
                gemm_frame.reborrow(),
            )?;
            sbr_gemm_with_frame(
                1.0,
                trail,
                -1.0,
                v_blk,
                uw_cm.as_ref(),
                par,
                gemm_frame.reborrow(),
            )?;
        }
        b0 += kb;
    }
    Ok(())
}

#[inline]
const fn bk_len(kb: usize) -> usize {
    kb
}

#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) fn bidiag_1stage_values_frame_bytes(m: usize, n: usize, par: Par) -> Result<usize> {
    let b_n = Workspace::bytes_for::<f64>(n.max(1))?;
    let b_m = Workspace::bytes_for::<f64>(m.max(1))?;
    let b_blk = bidiag_workspace_bytes(m, n, par)?;
    b_n.checked_add(b_n)
        .and_then(|v| v.checked_add(b_m))
        .and_then(|v| v.checked_add(b_n))
        .and_then(|v| v.checked_add(b_blk))
        .ok_or_else(bidiag_alloc_overflow)
}

/// Frame-backed 1-stage blocked/unblocked bidiagonal reduction (`0` heap allocations) for
/// values-only sub-crossover dimensions ($\min(m, n) < 256$).
#[allow(
    dead_code,
    reason = "Wave 3a values-only path wrapped publicly in Wave 3b."
)]
pub(super) fn bidiag_1stage_values_with_frame(
    a: MatMut<'_, f64>,
    d: &mut [f64],
    e: &mut [f64],
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (m, n) = a.shape();
    let (tau_u, f1) = frame.try_alloc::<f64>(n.max(1))?;
    let (tau_v, f2) = f1.try_alloc::<f64>(n.saturating_sub(2).max(1))?;
    let (work_buf, f3) = f2.try_alloc::<f64>(m.max(1))?;
    let (row_buf, blk_frame) = f3.try_alloc::<f64>(n.max(1))?;
    let tv = if n >= 2 { &mut tau_v[..n - 2] } else { &mut [] };
    bidiag_reduce_with_frame(
        a,
        d,
        e,
        &mut tau_u[..n],
        tv,
        &mut work_buf[..m],
        &mut row_buf[..n],
        par,
        blk_frame,
    )
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "rayon")]
    use super::{Par, reduce_panel_dlabrd};

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_bidiagonal_panel_preserves_serial_reduction_order() {
        // The right and left products cross the 448-entry split at different steps.
        let (m, n) = (451, 449);
        let run = |par| {
            let mut a =
                linearspan_core::Mat::from_fn(m, n, |i, j| ((i + 19 * j + 3) % 107) as f64 - 53.0);
            let mut x = linearspan_core::Mat::zeros(m, 4);
            let mut y = linearspan_core::Mat::zeros(n, 4);
            reduce_panel_dlabrd(
                par,
                a.as_mut(),
                4,
                x.as_mut(),
                y.as_mut(),
                linearspan_core::Mat::zeros(4, n).as_mut(),
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &mut [0.0; 5],
                &mut vec![0.0; n],
                &mut vec![f64::NAN; 3 * m],
            )
            .unwrap();
            [x, y]
        };
        for (seq, threaded) in run(Par::Seq).into_iter().zip(run(Par::Threads(3))) {
            for j in 0..4 {
                for i in 0..seq.nrows() {
                    assert!(seq[(i, j)].is_finite());
                    assert_eq!(
                        seq[(i, j)].to_bits(),
                        threaded[(i, j)].to_bits(),
                        "({i}, {j})"
                    );
                }
            }
        }
    }

    #[test]
    fn rounded_products_alone_cannot_prove_rank_one() {
        for e in [-199, 0, 199] {
            let z = crate::pow2_f64(e);
            // (1 + 2^-52) (1 - 2^-53) rounds to one but is strictly larger.
            let a = [z, z.next_up(), z.next_down(), z];
            assert_eq!(a[0] * a[3], a[1] * a[2]);
            assert_eq!(super::outer_pivot(&a, 2), None);
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn overflowing_bidiag_panel_fails_identically_across_partitions() {
        let n = super::PAR_GEMV_MIN + 5;
        let run = |par| {
            let mut a = linearspan_core::Mat::zeros(n, n);
            a[(0, 0)] = 1.0;
            a[(1, 0)] = 1.0;
            a[(0, 1)] = f64::MAX;
            a[(1, 1)] = f64::MAX;
            let mut x = linearspan_core::Mat::zeros(n, 1);
            let mut y = linearspan_core::Mat::zeros(n, 1);
            reduce_panel_dlabrd(
                par,
                a.as_mut(),
                1,
                x.as_mut(),
                y.as_mut(),
                linearspan_core::Mat::zeros(1, n).as_mut(),
                &mut [0.0],
                &mut [0.0],
                &mut [0.0],
                &mut [0.0],
                &mut [0.0; 2],
                &mut vec![0.0; n],
                &mut vec![f64::NAN; 3 * n],
            )
        };
        let expected = run(Par::Seq);
        assert!(matches!(
            expected,
            Err(super::Error::NumericalInstability { .. })
        ));
        assert_eq!(run(Par::Threads(4)), expected);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn thin_svd_and_symeig_are_bit_identical_across_threads_and_accurate() {
        use crate::{SymEig, ThinSvd, ThinSvdBuffer};
        use linearspan_blas::gemm;
        use linearspan_core::{Mat, Workspace};

        let check_svd = |a: &Mat<f64>| {
            let (m, n) = a.shape();
            let k = m.min(n);
            let seq = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            let mut buf = ThinSvdBuffer::default();
            let mut ws = Workspace::new();
            for threads in [2, 3, 4] {
                let par =
                    ThinSvd::factor_thin_into(a.as_ref(), Par::Threads(threads), &mut buf, &mut ws)
                        .unwrap();
                for (lhs, rhs) in seq.singular_values().iter().zip(par.singular_values()) {
                    assert_eq!(
                        lhs.to_bits(),
                        rhs.to_bits(),
                        "s mismatch {m}x{n} t={threads}"
                    );
                }
                for (&lhs, &rhs) in seq
                    .u()
                    .as_storage_slice()
                    .iter()
                    .zip(par.u().as_storage_slice())
                {
                    assert_eq!(
                        lhs.to_bits(),
                        rhs.to_bits(),
                        "U mismatch {m}x{n} t={threads}"
                    );
                }
                for (&lhs, &rhs) in seq
                    .v()
                    .as_storage_slice()
                    .iter()
                    .zip(par.v().as_storage_slice())
                {
                    assert_eq!(
                        lhs.to_bits(),
                        rhs.to_bits(),
                        "V mismatch {m}x{n} t={threads}"
                    );
                }
            }
            // Verify reconstruction ||A - U S V^T||_F / ||A||_F and orthogonality <= 1e-12.
            let mut us = Mat::zeros(m, k);
            for j in 0..k {
                let sj = seq.singular_values()[j];
                for i in 0..m {
                    us[(i, j)] = seq.u()[(i, j)] * sj;
                }
            }
            let recon = gemm(us.as_ref(), seq.v().transpose(), Par::Seq).unwrap();
            let diff_mat = Mat::from_fn(m, n, |i, j| a[(i, j)] - recon[(i, j)]);
            let rel_err = linearspan_core::frobenius_norm(diff_mat.as_ref()).unwrap()
                / linearspan_core::frobenius_norm(a.as_ref()).unwrap();
            assert!(rel_err <= 1e-12, "recon err {m}x{n}: {rel_err:.3e}");
            let utu = gemm(seq.u().transpose(), seq.u(), Par::Seq).unwrap();
            let vtv = gemm(seq.v().transpose(), seq.v(), Par::Seq).unwrap();
            let mut u_orth = 0.0;
            let mut v_orth = 0.0;
            for j in 0..k {
                for i in 0..k {
                    let du = utu[(i, j)] - f64::from(i == j);
                    let dv = vtv[(i, j)] - f64::from(i == j);
                    u_orth += du * du;
                    v_orth += dv * dv;
                }
            }
            assert!(u_orth.sqrt() <= 1e-12, "U orth {m}x{n}: {}", u_orth.sqrt());
            assert!(v_orth.sqrt() <= 1e-12, "V orth {m}x{n}: {}", v_orth.sqrt());
        };

        // Non-divisible square, moderate tall, QR-prereduced tall, and wide QR-prereduced.
        for &(m, n) in &[(261_usize, 261_usize), (341, 261), (451, 261), (261, 451)] {
            let a = Mat::from_fn(m, n, |i, j| {
                let v = (((i * 971 + j * 37 + i * j * 11) % 1009) as f64 - 504.0) / 509.0;
                if i == j { v + 2.0 } else { v }
            });
            check_svd(&a);
        }

        // Grcar nonsymmetric + extreme scales (subnormal & near-overflow) + rank-deficient Walsh.
        let grcar = Mat::from_fn(261, 261, |i, j| {
            if i == j + 1 {
                -1.0
            } else if j >= i && j <= i + 3 {
                1.0
            } else {
                0.0
            }
        });
        check_svd(&grcar);

        let scaled_hi = Mat::from_fn(261, 261, |i, j| grcar[(i, j)] * 1e295);
        check_svd(&scaled_hi);

        let scaled_lo = Mat::from_fn(261, 261, |i, j| grcar[(i, j)] * 1e-295);
        check_svd(&scaled_lo);

        // Rank-deficient Walsh-like block matrix (exact rank 16 in 261x261).
        let walsh = Mat::from_fn(261, 261, |i, j| {
            let r = i % 16;
            let c = j % 16;
            if (r & c).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        });
        let svd_w = ThinSvd::factor_thin_with_par(walsh.as_ref(), Par::Threads(4)).unwrap();
        assert_eq!(svd_w.rank(None).unwrap(), 16);

        // SymEig 0-ULP determinism on 261x261 across thread counts (D&C + WY slabs).
        let sym = Mat::from_fn(261, 261, |i, j| {
            let lo = i.min(j);
            let hi = i.max(j);
            (((lo * 73 + hi * 19 + lo * hi * 5) % 1009) as f64 - 504.0) / 512.0
        });
        let e_seq = SymEig::factor_with_par(sym.as_ref(), Par::Seq).unwrap();
        for threads in [2, 3, 4] {
            let e_par = SymEig::factor_with_par(sym.as_ref(), Par::Threads(threads)).unwrap();
            for (x, y) in e_seq.eigenvalues().iter().zip(e_par.eigenvalues()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            for (&x, &y) in e_seq
                .eigenvectors()
                .as_storage_slice()
                .iter()
                .zip(e_par.eigenvectors().as_storage_slice())
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }
}
