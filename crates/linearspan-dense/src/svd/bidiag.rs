//! Blocked (`dgebrd` + `dlabrd`) and unblocked (`dgebd2`) Golub–Kahan Householder upper
//! bidiagonalization $U_B^\top A V_B = B$ for $m \ge n$, blocked compact-WY QR pre-reduction for
//! tall-skinny inputs ($m \ge 1.6 n$), and backward compact-WY (`dorgbr`) accumulation of thin
//! $U_B \in \mathbb{R}^{m \times n}$ and $V_B \in \mathbb{R}^{n \times n}$.

use crate::spectral::checked_reflector;
use linearspan_blas::{
    apply_block_householder_left_in_place, apply_block_householder_transpose_left_in_place,
    blas2::gemv_panel_into, build_block_householder_t, gemm_into, ger_into, householder_reflector,
    scal,
};
use linearspan_core::{Error, Mat, MatMut, MatRef, Par, Result, Workspace, two_prod, two_sum};

/// Panel block size for `dgebrd`/`dlabrd` blocked Golub–Kahan bidiagonalization and `dorgbr`
/// compact-WY accumulation.
#[cfg(not(miri))]
pub(crate) const BIDIAG_NB: usize = 32;
#[cfg(miri)]
pub(crate) const BIDIAG_NB: usize = 16;

// Near the end of DGEBRD the trailing matrix fits in cache. The extra
// passes in DGEBD2 cost less than building and correcting both panel
// products. Keep the crossover independent of the thread budget.
pub(super) const UNBLOCKED_COLS: usize = 144;
const _: () = assert!(UNBLOCKED_COLS > BIDIAG_NB);

/// Partition the long output vectors of the blocked reduction.
pub(super) const PAR_GEMV_MIN: usize = 320;

/// Panel block size for tall-skinny compact-WY QR pre-reduction (`m >= 1.6 * n`).
#[cfg(not(miri))]
pub(crate) const SVD_QR_NB: usize = 48;
#[cfg(miri)]
pub(crate) const SVD_QR_NB: usize = 16;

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
) -> Result<()> {
    let mr = m_mat.nrows();
    let nc = m_mat.ncols();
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
            crate::spectral::parallel_segments(par, y_sub, PAR_GEMV_MIN, |offset, chunk| {
                gemv_panel_into(
                    0.0,
                    chunk,
                    1.0,
                    m_rect.subcols(offset, chunk.len())?.transpose(),
                    v_l,
                )
            })?;

            if l > 0 {
                let v_prev = m_ref.submatrix(l, 0, mr - l, l)?;
                let y_prev = y_prev_cols.as_ref().submatrix(l + 1, 0, nc - l - 1, l)?;
                gemv_panel_into(0.0, &mut z_buf[..l], 1.0, v_prev.transpose(), v_l)?;
                gemv_panel_into(1.0, y_sub, -1.0, y_prev, &z_buf[..l])?;

                let x_prev = x_mat.as_ref().submatrix(l, 0, mr - l, l)?;
                let u_prev_t = right.as_ref().submatrix(0, l + 1, l, nc - l - 1)?;
                gemv_panel_into(0.0, &mut z_buf[..l], 1.0, x_prev.transpose(), v_l)?;
                gemv_panel_into(1.0, y_sub, -1.0, u_prev_t.transpose(), &z_buf[..l])?;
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
            crate::spectral::parallel_segments(par, x_sub, PAR_GEMV_MIN, |offset, chunk| {
                gemv_panel_into(0.0, chunk, 1.0, m_sub.subrows(offset, chunk.len())?, rslice)
            })?;

            let y_inc = y_mat.as_ref().submatrix(l + 1, 0, rlen, l + 1)?;
            let v_inc = m_ref.submatrix(l + 1, 0, mr - l - 1, l + 1)?;
            gemv_panel_into(0.0, &mut z_buf[..=l], 1.0, y_inc.transpose(), rslice)?;
            gemv_panel_into(1.0, x_sub, -1.0, v_inc, &z_buf[..=l])?;

            if l > 0 {
                let u_prev_t = right.as_ref().submatrix(0, l + 1, l, rlen)?;
                let x_prev = x_prev_cols.as_ref().submatrix(l + 1, 0, mr - l - 1, l)?;
                gemv_panel_into(0.0, &mut z_buf[..l], 1.0, u_prev_t, rslice)?;
                gemv_panel_into(1.0, x_sub, -1.0, x_prev, &z_buf[..l])?;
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
    x_store: Mat<f64>,
    y_store: Mat<f64>,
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
        use crate::reuse::{resize, resize_mat};
        // The final unblocked step needs a length-m vector. Earlier steps
        // reuse that allocation for a compact block of right reflectors.
        let panel_len = if n > UNBLOCKED_COLS {
            BIDIAG_NB.checked_mul(n).ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })?
        } else {
            0
        };
        resize(&mut self.work_buf, panel_len.max(m), 0.0)?;
        resize(&mut self.row_buf, n, 0.0)?;
        if n > UNBLOCKED_COLS {
            resize_mat(&mut self.x_store, m, BIDIAG_NB)?;
            resize_mat(&mut self.y_store, n, BIDIAG_NB)?;
        }
        Ok(())
    }
}

/// Reduce a column-major matrix `a` ($m \times n$, $m \ge n \ge 1$) to upper bidiagonal form
/// $U_B^\top A V_B = B$ (`LAPACK dgebrd`) using blocked BLAS-3 panel reductions (`BIDIAG_NB`) while
/// `n - k0 > UNBLOCKED_COLS` and finishing via [`bidiag_unblocked_col_major`].
#[allow(
    clippy::too_many_arguments,
    reason = "Bidiagonal, two sets of reflectors, execution policy and separate panel storage."
)]
pub(super) fn bidiag_reduce_in_place(
    mut a: MatMut<'_, f64>,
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
    let mut z_buf = [0.0; BIDIAG_NB + 1];
    panel.prepare(m, n)?;
    let PanelScratch {
        work_buf,
        row_buf,
        x_store,
        y_store,
    } = panel;
    let mut k0 = 0_usize;
    while n - k0 > UNBLOCKED_COLS {
        let mr = m - k0;
        let nc = n - k0;
        let nb = BIDIAG_NB;
        let rem_r = mr - nb;
        let rem_c = nc - nb;

        let mut sub = a.reborrow_mut().submatrix_mut(k0, k0, mr, nc)?;
        let mut x_mat = x_store.as_mut().subrows_mut(0, mr)?;
        let mut y_mat = y_store.as_mut().subrows_mut(0, nc)?;
        // GEMVs repeatedly consume these rows. Use stride nb instead of m.
        let mut packed = MatMut::from_col_major_slice_mut(&mut work_buf[..nb * nc], nb, nc)?;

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
        )?;

        let (left_panel, mut right_panel) = sub.split_at_col_mut(nb)?;
        let v_trail = left_panel.as_ref().subrows(nb, rem_r)?;
        let x_trail = x_mat.as_ref().subrows(nb, rem_r)?;

        {
            let y_trail = y_mat.as_ref().subrows(nb, rem_c)?;
            let m_trail = right_panel.reborrow_mut().subrows_mut(nb, rem_r)?;
            gemm_into(1.0, m_trail, -1.0, v_trail, y_trail.transpose(), par, ws)?;
        }

        // The right panel is already in GEMM order. No transpose via Y.
        let u_trail_t = packed.as_ref().subcols(nb, rem_c)?;
        let m_trail = right_panel.subrows_mut(nb, rem_r)?;
        gemm_into(1.0, m_trail, -1.0, x_trail, u_trail_t, par, ws)?;

        k0 += nb;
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

/// Accumulate thin left bidiagonal basis $U_B = H_0 \cdots H_{n-1} [I_n; 0] \in \mathbb{R}^{m \times n}$
/// and right bidiagonal basis $V_B = G_0 \cdots G_{n-3} = \operatorname{diag}(1, Q_V) \in \mathbb{R}^{n \times n}$
/// via backward BLAS-3 compact-WY block application (`LAPACK dorgbr`).
/// When `reduced` is set, apply the reflectors to every column of the
/// existing bidiagonal singular vectors. Otherwise start from the identity.
#[allow(
    clippy::too_many_arguments,
    reason = "The left and right reflectors, outputs and execution policy are distinct borrows."
)]
pub(crate) fn accumulate_bidiag_uv(
    a_factors: MatRef<'_, f64>,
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
        scratch.apply(a_factors, tau_u, u_out, BIDIAG_NB, par, ws)?;
        return scratch.apply(
            a_factors.transpose().subrows(1, n - 1)?,
            tau_v,
            v_out.subrows_mut(1, n - 1)?,
            BIDIAG_NB,
            par,
            ws,
        );
    }
    let mut t_buf = [0.0_f64; BIDIAG_NB * BIDIAG_NB];

    let num_u_blocks = n.div_ceil(BIDIAG_NB);
    for blk_idx in (0..num_u_blocks).rev() {
        let b0 = blk_idx * BIDIAG_NB;
        let kb = (n - b0).min(BIDIAG_NB);
        let v_blk = a_factors.submatrix(b0, b0, m - b0, kb)?;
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
        let k_v = n - 2;
        let sub_dim = n - 1;
        let a_t = a_factors.transpose();
        let num_v_blocks = k_v.div_ceil(BIDIAG_NB);
        for blk_idx in (0..num_v_blocks).rev() {
            let b0 = blk_idx * BIDIAG_NB;
            let kb = (k_v - b0).min(BIDIAG_NB);
            let rows = sub_dim - b0;

            let v_blk = a_t.submatrix(1 + b0, b0, rows, kb)?;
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
    let mut work = [0.0_f64; SVD_QR_NB];

    let mut b0 = 0_usize;
    while b0 < n {
        let kb = (n - b0).min(SVD_QR_NB);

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
                let (left, right) = qr.reborrow_mut().split_at_col_mut(j + 1)?;
                let v_col = left.as_ref().col(j)?;
                let v_full = v_col
                    .try_as_col_major_slice()
                    .ok_or_else(|| Error::InvalidInput {
                        detail: "blocked_qr_prereduce requires column-major storage".to_owned(),
                    })?;
                let v_vec = &v_full[j..m];
                let mut panel_rem = right.submatrix_mut(j, 0, m - j, rem_panel)?;
                let w = &mut work[..rem_panel];
                gemv_panel_into(0.0, w, 1.0, panel_rem.as_ref().transpose(), v_vec)?;
                ger_into(-tau, v_vec, w, panel_rem.reborrow_mut())?;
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

    r_out.fill(0.0);
    for j in 0..n {
        for i in 0..=j {
            r_out[(i, j)] = qr[(i, j)];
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
) -> Result<()> {
    let m = qr.nrows();
    let n = qr.ncols();
    u_full.reborrow_mut().subrows_mut(n, m - n)?.fill(0.0);

    let num_blocks = n.div_ceil(SVD_QR_NB);
    for blk_idx in (0..num_blocks).rev() {
        let b0 = blk_idx * SVD_QR_NB;
        let kb = (n - b0).min(SVD_QR_NB);
        let v_blk = qr.submatrix(b0, b0, m - b0, kb)?;
        let t_blk = t_factors.submatrix(0, b0, kb, kb)?;
        let u_sub = u_full.reborrow_mut().subrows_mut(b0, m - b0)?;
        apply_block_householder_left_in_place(v_blk, t_blk, u_sub, par, ws)?;
    }
    Ok(())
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
}
