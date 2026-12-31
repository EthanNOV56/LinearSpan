//! Supernodal direct, transposed, and blocked multi-RHS triangular solves for [`SparseLu`],
//! with zero-allocation `Workspace` staging and cold wide-exponent fallback.

use linearspan_blas::blas1::with_fma;
use linearspan_core::arena::with_tls_workspace;
use linearspan_core::norm::{pow2_exponent, scale_by_pow2_exp};
use linearspan_core::{
    Error, Mat, MatMut, MatRef, Result, Workspace, WorkspaceFrame, validate_finite_mat_named,
};

use crate::equilibration::{SCALE_EXP_THRESHOLD, needs_scaling};
use crate::{filled_vec, validate_finite_slice};

use super::SparseLu;

const SAFE_INTERMEDIATE_LO: f64 = f64::from_bits((1023_u64 - 448) << 52);
const SAFE_INTERMEDIATE_HI: f64 = f64::from_bits((1023_u64 + 448) << 52);
const EXP_FIRST: u32 = (1023 - SCALE_EXP_THRESHOLD) as u32;
const EXP_SPAN: u32 = (2 * SCALE_EXP_THRESHOLD) as u32;

#[derive(Clone, Copy)]
enum RhsSource<'a> {
    Slice(&'a [f64]),
    MatCol(MatRef<'a, f64>, usize),
}

#[inline(always)]
fn rhs_at(src: RhsSource<'_>, idx: usize) -> f64 {
    match src {
        RhsSource::Slice(s) => s[idx],
        RhsSource::MatCol(m, col) => m[(idx, col)],
    }
}

#[inline(always)]
fn check_dim(actual: usize, expected: usize, context: &str) -> Result<()> {
    if actual != expected {
        return Err(Error::DimensionMismatch {
            context: context.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

#[inline(always)]
fn sf_norm(m: f64, e: i64) -> (f64, i64) {
    if m == 0.0 {
        return (0.0, 0);
    }
    let ev = pow2_exponent(m);
    (scale_by_pow2_exp(m, -ev), e + i64::from(ev))
}

#[inline(always)]
fn sf_sub_prod(acc_m: f64, acc_e: i64, coeff: f64, x_m: f64, x_e: i64) -> (f64, i64) {
    if coeff == 0.0 || x_m == 0.0 {
        return (acc_m, acc_e);
    }
    let (cm, ce) = sf_norm(coeff, 0);
    let (mut pm, mut pe) = (-cm * x_m, ce + x_e);
    if pm.abs() >= 2.0 {
        pm *= 0.5;
        pe += 1;
    }
    if acc_m == 0.0 {
        return (pm, pe);
    }
    match acc_e - pe {
        d if d > 60 => (acc_m, acc_e),
        d if d < -60 => (pm, pe),
        d if d >= 0 => sf_norm(acc_m + scale_by_pow2_exp(pm, -(d as i32)), acc_e),
        d => sf_norm(pm + scale_by_pow2_exp(acc_m, d as i32), pe),
    }
}

#[inline(always)]
fn sf_div_f64(m: f64, e: i64, denom: f64) -> (f64, i64) {
    if m == 0.0 {
        return (0.0, 0);
    }
    let (dm, de) = sf_norm(denom, 0);
    sf_norm(m / dm, e - de)
}

#[inline(always)]
fn sf_restore(m: f64, e: i64, extra_exp: i64) -> Result<f64> {
    if m == 0.0 {
        return Ok(0.0);
    }
    let te = e + extra_exp;
    if te < -1075 {
        return Ok(0.0_f64.copysign(m));
    }
    if te <= 1023 {
        let v = scale_by_pow2_exp(m, te as i32);
        if v.is_finite() {
            return Ok(v);
        }
    }
    Err(Error::NumericalInstability {
        detail: "SparseLu solution component overflowed binary64 range".to_owned(),
    })
}

#[inline(always)]
fn sf_sub_slice(
    rows: &[u32],
    vals: &[f64],
    mut s: (f64, i64),
    wm: &[f64],
    we: &[i64],
) -> (f64, i64) {
    for (&i, &c) in rows.iter().zip(vals) {
        s = sf_sub_prod(s.0, s.1, c, wm[i as usize], we[i as usize]);
    }
    s
}

#[inline(always)]
fn sf_scatter_slice(rows: &[u32], vals: &[f64], x: (f64, i64), wm: &mut [f64], we: &mut [i64]) {
    for (&i, &c) in rows.iter().zip(vals) {
        let idx = i as usize;
        (wm[idx], we[idx]) = sf_sub_prod(wm[idx], we[idx], c, x.0, x.1);
    }
}

/// Fused single-pass RHS classification returning `Ok((all_zero, needs_scale))`, or
/// `Err(Error::NonFiniteInput)` at the exact first non-finite index.
#[inline]
fn classify_rhs_slice(rhs: &[f64]) -> Result<(bool, bool)> {
    let (mut any_nz, mut wide, mut nonfin) = (false, false, false);
    for &v in rhs {
        let bits = v.to_bits() & (u64::MAX >> 1);
        let nz = bits != 0;
        let exp = (bits >> 52) as u32;
        any_nz |= nz;
        nonfin |= exp == 0x7ff;
        wide |= nz & (exp.wrapping_sub(EXP_FIRST) > EXP_SPAN);
    }
    if nonfin {
        validate_finite_slice(rhs, "rhs")?;
    }
    Ok((!any_nz, wide))
}

#[inline]
fn col_has_nonzero(rhs: MatRef<'_, f64>, col: usize) -> bool {
    let n = rhs.nrows();
    if let Some((data, cs)) = rhs.try_strided_col_major() {
        return data[col * cs..col * cs + n].iter().any(|&v| v != 0.0);
    }
    (0..n).any(|i| rhs[(i, col)] != 0.0)
}

#[inline]
fn strip_needs_scaling(rhs: MatRef<'_, f64>, col_off: usize, width: usize) -> bool {
    let n = rhs.nrows();
    if let Some((d, cs)) = rhs.try_strided_col_major() {
        return (0..width).any(|r| needs_scaling(&d[(col_off + r) * cs..(col_off + r) * cs + n]));
    }
    if let Some((d, rs)) = rhs.try_strided_row_major() {
        return (0..n).any(|i| needs_scaling(&d[i * rs + col_off..i * rs + col_off + width]));
    }
    (0..width).any(|r| {
        (0..n).any(|i| {
            let v = rhs[(i, col_off + r)];
            v != 0.0 && ((v.abs().to_bits() >> 52) as u32).wrapping_sub(EXP_FIRST) > EXP_SPAN
        })
    })
}

#[inline(always)]
fn contiguous_tail_start(off: &[u32], min_row: usize) -> Option<usize> {
    let (ms, r0) = (off.len(), *off.first()?);
    if ms < 8 || (r0 as usize) < min_row || off[ms - 1] != r0.checked_add((ms - 1) as u32)? {
        return None;
    }
    off.windows(2)
        .all(|p| p[1] == p[0] + 1)
        .then_some(r0 as usize)
}

#[inline(always)]
fn sparse_dot_4way(rows: &[u32], vals: &[f64], w: &[f64]) -> f64 {
    let len = rows.len().min(vals.len());
    let ((rc, rr), (vc, vr)) = (rows[..len].as_chunks::<4>(), vals[..len].as_chunks::<4>());
    let mut a = [0.0_f64; 4];
    for (r4, v4) in rc.iter().zip(vc) {
        for l in 0..4 {
            a[l] = v4[l].mul_add(w[r4[l] as usize], a[l]);
        }
    }
    let mut tail = 0.0_f64;
    for (&r, &v) in rr.iter().zip(vr) {
        tail = v.mul_add(w[r as usize], tail);
    }
    ((a[0] + a[1]) + (a[2] + a[3])) + tail
}

#[inline(always)]
fn sparse_axpy_4way(rows: &[u32], vals: &[f64], alpha: f64, w: &mut [f64]) {
    let len = rows.len().min(vals.len());
    let ((rc, rr), (vc, vr)) = (rows[..len].as_chunks::<4>(), vals[..len].as_chunks::<4>());
    for (r4, v4) in rc.iter().zip(vc) {
        for (&r, &v) in r4.iter().zip(v4) {
            w[r as usize] = v.mul_add(alpha, w[r as usize]);
        }
    }
    for (&r, &v) in rr.iter().zip(vr) {
        w[r as usize] = v.mul_add(alpha, w[r as usize]);
    }
}

#[inline(always)]
fn dense_axpy_k_cols<const K: usize>(dst: &mut [f64], cols: [&[f64]; K], alphas: [f64; K]) {
    let len = cols.iter().fold(dst.len(), |acc, col| acc.min(col.len()));
    let (cd, rd) = dst[..len].as_chunks_mut::<4>();
    let chs: [&[[f64; 4]]; K] = core::array::from_fn(|c| cols[c][..len].as_chunks::<4>().0);
    let rms: [&[f64]; K] = core::array::from_fn(|c| cols[c][..len].as_chunks::<4>().1);
    for (i, d) in cd.iter_mut().enumerate() {
        for l in 0..4 {
            for (ch, &a) in chs.iter().zip(&alphas) {
                d[l] = ch[i][l].mul_add(a, d[l]);
            }
        }
    }
    for (i, d) in rd.iter_mut().enumerate() {
        for (rm, &a) in rms.iter().zip(&alphas) {
            *d = rm[i].mul_add(a, *d);
        }
    }
}

#[inline(always)]
fn gemv_t_k_cols<const K: usize>(tail: &[f64], cols: [&[f64]; K]) -> [f64; K] {
    let len = cols.iter().fold(tail.len(), |acc, col| acc.min(col.len()));
    let (ct, rt) = tail[..len].as_chunks::<4>();
    let chs: [&[[f64; 4]]; K] = core::array::from_fn(|c| cols[c][..len].as_chunks::<4>().0);
    let rms: [&[f64]; K] = core::array::from_fn(|c| cols[c][..len].as_chunks::<4>().1);
    let mut s = [[0.0_f64; 4]; K];
    for (i, t) in ct.iter().enumerate() {
        for l in 0..4 {
            for (sc, ch) in s.iter_mut().zip(&chs) {
                sc[l] = ch[i][l].mul_add(t[l], sc[l]);
            }
        }
    }
    let mut rem = [0.0_f64; K];
    for (i, &tv) in rt.iter().enumerate() {
        for (rc, rm) in rem.iter_mut().zip(&rms) {
            *rc = rm[i].mul_add(tv, *rc);
        }
    }
    core::array::from_fn(|c| ((s[c][0] + s[c][1]) + (s[c][2] + s[c][3])) + rem[c])
}

#[inline(always)]
fn dense_dot_4way(a: &[f64], b: &[f64]) -> f64 {
    gemv_t_k_cols::<1>(b, [a])[0]
}

#[inline(always)]
fn dense_mul_k_cols<const K: usize>(dst: &mut [f64], cols: [&[f64]; K], alphas: [f64; K]) {
    let len = cols.iter().fold(dst.len(), |acc, col| acc.min(col.len()));
    let (cd, rd) = dst[..len].as_chunks_mut::<4>();
    let chs: [&[[f64; 4]]; K] = core::array::from_fn(|c| cols[c][..len].as_chunks::<4>().0);
    let rms: [&[f64]; K] = core::array::from_fn(|c| cols[c][..len].as_chunks::<4>().1);
    for (i, d) in cd.iter_mut().enumerate() {
        for l in 0..4 {
            let mut acc = chs[0][i][l] * alphas[0];
            for k in 1..K {
                acc = chs[k][i][l].mul_add(alphas[k], acc);
            }
            d[l] = acc;
        }
    }
    for (i, d) in rd.iter_mut().enumerate() {
        let mut acc = rms[0][i] * alphas[0];
        for k in 1..K {
            acc = rms[k][i].mul_add(alphas[k], acc);
        }
        *d = acc;
    }
}

#[inline(always)]
fn dense_axpy_slice_cols(dst: &mut [f64], cols: &[&[f64]], alphas: &[f64]) {
    let mut c = 0_usize;
    let k = cols.len();
    while c + 4 <= k {
        dense_axpy_k_cols::<4>(
            dst,
            [cols[c], cols[c + 1], cols[c + 2], cols[c + 3]],
            [alphas[c], alphas[c + 1], alphas[c + 2], alphas[c + 3]],
        );
        c += 4;
    }
    match k - c {
        3 => dense_axpy_k_cols::<3>(
            dst,
            [cols[c], cols[c + 1], cols[c + 2]],
            [alphas[c], alphas[c + 1], alphas[c + 2]],
        ),
        2 => dense_axpy_k_cols::<2>(dst, [cols[c], cols[c + 1]], [alphas[c], alphas[c + 1]]),
        1 => dense_axpy_k_cols::<1>(dst, [cols[c]], [alphas[c]]),
        _ => {}
    }
}

#[inline(always)]
fn gemv_t_slice_cols(tail: &[f64], cols: &[&[f64]], out: &mut [f64]) {
    let mut c = 0_usize;
    let k = cols.len();
    while c + 4 <= k {
        let dots = gemv_t_k_cols::<4>(tail, [cols[c], cols[c + 1], cols[c + 2], cols[c + 3]]);
        for (yc, d) in out[c..c + 4].iter_mut().zip(dots) {
            *yc -= d;
        }
        c += 4;
    }
    match k - c {
        3 => {
            let dots = gemv_t_k_cols::<3>(tail, [cols[c], cols[c + 1], cols[c + 2]]);
            for (yc, d) in out[c..c + 3].iter_mut().zip(dots) {
                *yc -= d;
            }
        }
        2 => {
            let dots = gemv_t_k_cols::<2>(tail, [cols[c], cols[c + 1]]);
            out[c] -= dots[0];
            out[c + 1] -= dots[1];
        }
        1 => out[c] -= dense_dot_4way(cols[c], tail),
        _ => {}
    }
}

#[inline(always)]
fn solve_l_fixed<const K: usize>(block: &[f64], hs: usize, off: &[u32], s0: usize, w: &mut [f64]) {
    let ms = hs - K;
    let mut y: [f64; K] = core::array::from_fn(|c| w[s0 + c]);
    for c in 0..K {
        let yc = y[c];
        for r in (c + 1)..K {
            y[r] = (-block[c * hs + r]).mul_add(yc, y[r]);
        }
    }
    w[s0 + 1..s0 + K].copy_from_slice(&y[1..]);
    if ms == 0 || !y.iter().any(|&v| v != 0.0) {
        return;
    }
    let cols: [&[f64]; K] = core::array::from_fn(|c| &block[c * hs + K..c * hs + hs]);
    let neg_y = y.map(|v| -v);
    if let Some(r0) = contiguous_tail_start(off, s0 + K) {
        dense_axpy_slice_cols(&mut w[r0..r0 + ms], &cols, &neg_y);
    } else {
        for (i, &r) in off.iter().enumerate() {
            let dst = &mut w[r as usize];
            let mut a0 = *dst;
            let mut a1 = 0.0_f64;
            for k in 0..K {
                if k & 1 == 0 {
                    a0 = cols[k][i].mul_add(neg_y[k], a0);
                } else {
                    a1 = cols[k][i].mul_add(neg_y[k], a1);
                }
            }
            *dst = a0 + a1;
        }
    }
}

#[inline(always)]
fn solve_lt_fixed<const K: usize>(block: &[f64], hs: usize, off: &[u32], s0: usize, w: &mut [f64]) {
    let ms = hs - K;
    let mut y: [f64; K] = core::array::from_fn(|c| w[s0 + c]);
    if ms > 0 {
        let cols: [&[f64]; K] = core::array::from_fn(|c| &block[c * hs + K..c * hs + hs]);
        if let Some(r0) = contiguous_tail_start(off, s0 + K) {
            gemv_t_slice_cols(&w[r0..r0 + ms], &cols, &mut y);
        } else if K <= 6 {
            let (mut a, mut b) = ([0.0_f64; K], [0.0_f64; K]);
            for i in (0..(ms & !1)).step_by(2) {
                let (w0, w1) = (w[off[i] as usize], w[off[i + 1] as usize]);
                for ((ac, bc), col) in a.iter_mut().zip(&mut b).zip(&cols) {
                    *ac = col[i].mul_add(w0, *ac);
                    *bc = col[i + 1].mul_add(w1, *bc);
                }
            }
            if ms & 1 != 0 {
                let last = ms - 1;
                let wr = w[off[last] as usize];
                for (ac, col) in a.iter_mut().zip(&cols) {
                    *ac = col[last].mul_add(wr, *ac);
                }
            }
            for ((yc, av), bv) in y.iter_mut().zip(a).zip(b) {
                *yc -= av + bv;
            }
        } else {
            let mut a = [0.0_f64; K];
            for (i, &r) in off.iter().enumerate() {
                let wr = w[r as usize];
                for (ac, col) in a.iter_mut().zip(&cols) {
                    *ac = col[i].mul_add(wr, *ac);
                }
            }
            for (yc, av) in y.iter_mut().zip(a) {
                *yc -= av;
            }
        }
    }
    for c in (0..K - 1).rev() {
        for r in (c + 1)..K {
            y[c] = (-block[c * hs + r]).mul_add(y[r], y[c]);
        }
    }
    w[s0..s0 + K].copy_from_slice(&y);
}

#[inline(always)]
fn accum_l21_y_sub(dst: &mut [f64], blk: &[f64], hs: usize, ns: usize, y: &[f64]) {
    let mut c = 0_usize;
    while c + 4 <= ns {
        let ys: [f64; 4] = core::array::from_fn(|j| y[c + j]);
        if ys.iter().any(|&v| v != 0.0) {
            let cols = core::array::from_fn(|j| &blk[(c + j) * hs + ns..(c + j) * hs + hs]);
            dense_axpy_k_cols::<4>(dst, cols, ys.map(|v| -v));
        }
        c += 4;
    }
    let rem = ns - c;
    if rem > 0 && y[c..ns].iter().any(|&v| v != 0.0) {
        match rem {
            3 => {
                let cols = core::array::from_fn(|j| &blk[(c + j) * hs + ns..(c + j) * hs + hs]);
                dense_axpy_k_cols::<3>(dst, cols, [-y[c], -y[c + 1], -y[c + 2]]);
            }
            2 => {
                let cols = core::array::from_fn(|j| &blk[(c + j) * hs + ns..(c + j) * hs + hs]);
                dense_axpy_k_cols::<2>(dst, cols, [-y[c], -y[c + 1]]);
            }
            _ => dense_axpy_k_cols::<1>(dst, [&blk[c * hs + ns..c * hs + hs]], [-y[c]]),
        }
    }
}

#[inline(always)]
fn compute_l21_y_scratch(sc: &mut [f64], blk: &[f64], hs: usize, ns: usize, y: &[f64]) -> bool {
    let mut init = false;
    let mut c = 0_usize;
    while c + 4 <= ns {
        let ys: [f64; 4] = core::array::from_fn(|j| y[c + j]);
        if ys.iter().any(|&v| v != 0.0) {
            let cols = core::array::from_fn(|j| &blk[(c + j) * hs + ns..(c + j) * hs + hs]);
            if !init {
                dense_mul_k_cols::<4>(sc, cols, ys);
                init = true;
            } else {
                dense_axpy_k_cols::<4>(sc, cols, ys);
            }
        }
        c += 4;
    }
    let rem = ns - c;
    if rem > 0 && y[c..ns].iter().any(|&v| v != 0.0) {
        match rem {
            3 => {
                let cols = core::array::from_fn(|j| &blk[(c + j) * hs + ns..(c + j) * hs + hs]);
                let ys = [y[c], y[c + 1], y[c + 2]];
                if !init {
                    dense_mul_k_cols::<3>(sc, cols, ys);
                } else {
                    dense_axpy_k_cols::<3>(sc, cols, ys);
                }
            }
            2 => {
                let cols = core::array::from_fn(|j| &blk[(c + j) * hs + ns..(c + j) * hs + hs]);
                let ys = [y[c], y[c + 1]];
                if !init {
                    dense_mul_k_cols::<2>(sc, cols, ys);
                } else {
                    dense_axpy_k_cols::<2>(sc, cols, ys);
                }
            }
            _ => {
                let cols = [&blk[c * hs + ns..c * hs + hs]];
                if !init {
                    dense_mul_k_cols::<1>(sc, cols, [y[c]]);
                } else {
                    dense_axpy_k_cols::<1>(sc, cols, [y[c]]);
                }
            }
        }
        init = true;
    }
    init
}

#[inline(always)]
fn strip_axpy<const R: usize>(dst: &mut [f64; R], src: &[f64; R], alpha: f64) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = alpha.mul_add(s, *d);
    }
}

#[inline(always)]
fn row_has_nz<const R: usize>(row: &[f64; R]) -> bool {
    row.iter().any(|&v| v != 0.0)
}

#[inline(always)]
fn write_strip_col<const R: usize>(w_strip: &mut [[f64; R]], r: usize, vals: &[f64]) {
    for (row, &val) in w_strip.iter_mut().zip(vals) {
        row[r] = val;
    }
}

impl SparseLu {
    #[inline(always)]
    fn exp_at(&self, orig: usize, use_col: bool) -> i32 {
        if !self.scaled {
            0
        } else if use_col {
            self.col_exps[orig]
        } else {
            self.row_exps[orig]
        }
    }

    #[inline(always)]
    fn perms<const TRANSPOSE: bool>(&self) -> (&[usize], &[usize]) {
        let cp = &self.symbolic.inner.col_perm;
        if TRANSPOSE {
            (cp, &self.row_perm)
        } else {
            (&self.row_perm, cp)
        }
    }

    #[inline(always)]
    fn u_off(&self, k: usize) -> (&[u32], &[f64]) {
        let (st, en) = (self.u_col_ptr[k], self.u_col_ptr[k + 1]);
        (&self.u_row_idx[st..en], &self.u_values[st..en])
    }

    #[inline(always)]
    fn sup_parts(&self, s: usize) -> (usize, usize, usize, &[f64], &[u32]) {
        let (s0, s1) = (self.sup_col_ptr[s], self.sup_col_ptr[s + 1]);
        let (r_st, r_en) = (self.sup_row_ptr[s], self.sup_row_ptr[s + 1]);
        let ns = s1 - s0;
        let blk = &self.l_sup_vals[self.sup_val_ptr[s]..self.sup_val_ptr[s + 1]];
        let off = &self.l_sup_row_idx[r_st + ns..r_en];
        (s0, ns, r_en - r_st, blk, off)
    }

    #[inline(always)]
    fn solve_lu_dispatch<const TRANSPOSE: bool>(&self, w: &mut [f64], ts: &mut [f64]) {
        if TRANSPOSE {
            self.solve_lu_t_in_place(w, ts);
        } else {
            self.solve_lu_in_place(w, ts);
        }
    }

    #[inline(never)]
    fn solve_lu_in_place(&self, w: &mut [f64], tail_scratch: &mut [f64]) {
        with_fma(
            #[inline(always)]
            || {
                for s in 0..self.n_sup {
                    let (s0, ns, hs, blk, off) = self.sup_parts(s);
                    let (s1, ms) = (s0 + ns, off.len());
                    match ns {
                        1 => {
                            if w[s0] != 0.0 && ms > 0 {
                                sparse_axpy_4way(off, &blk[1..hs], -w[s0], w);
                            }
                        }
                        2 => solve_l_fixed::<2>(blk, hs, off, s0, w),
                        3 => solve_l_fixed::<3>(blk, hs, off, s0, w),
                        4 => solve_l_fixed::<4>(blk, hs, off, s0, w),
                        5 => solve_l_fixed::<5>(blk, hs, off, s0, w),
                        6 => solve_l_fixed::<6>(blk, hs, off, s0, w),
                        7 => solve_l_fixed::<7>(blk, hs, off, s0, w),
                        8 => solve_l_fixed::<8>(blk, hs, off, s0, w),
                        _ => {
                            let y_sup = &mut w[s0..s1];
                            for c in 0..ns {
                                let yc = y_sup[c];
                                if yc != 0.0 && c + 1 < ns {
                                    let col = &blk[c * hs + c + 1..c * hs + ns];
                                    dense_axpy_k_cols::<1>(&mut y_sup[c + 1..ns], [col], [-yc]);
                                }
                            }
                            if ms > 0 && y_sup.iter().any(|&v| v != 0.0) {
                                if let Some(r0) = contiguous_tail_start(off, s1) {
                                    let (wh, wt) = w.split_at_mut(s1);
                                    let dst = &mut wt[r0 - s1..r0 - s1 + ms];
                                    accum_l21_y_sub(dst, blk, hs, ns, &wh[s0..s1]);
                                } else {
                                    let sc = &mut tail_scratch[..ms];
                                    if compute_l21_y_scratch(sc, blk, hs, ns, &w[s0..s1]) {
                                        let (oc, or) = off.as_chunks::<4>();
                                        let (tc, tr) = sc.as_chunks::<4>();
                                        for (r4, t4) in oc.iter().zip(tc) {
                                            w[r4[0] as usize] -= t4[0];
                                            w[r4[1] as usize] -= t4[1];
                                            w[r4[2] as usize] -= t4[2];
                                            w[r4[3] as usize] -= t4[3];
                                        }
                                        for (&r, &t) in or.iter().zip(tr) {
                                            w[r as usize] -= t;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for s in (0..self.n_sup).rev() {
                    let (s0, ns, hs, blk, _) = self.sup_parts(s);
                    let mut c_end = ns;
                    if ns >= 8 {
                        while c_end >= 4 {
                            let c0 = c_end - 4;
                            let mut zs = [0.0_f64; 4];
                            for j in (0..4).rev() {
                                let c = c0 + j;
                                let (k, b) = (s0 + c, c * hs);
                                let zk = w[k] / blk[b + c];
                                w[k] = zk;
                                zs[j] = zk;
                                if zk != 0.0 {
                                    for r in 0..j {
                                        w[s0 + c0 + r] =
                                            blk[b + c0 + r].mul_add(-zk, w[s0 + c0 + r]);
                                    }
                                    let (ur, uv) = self.u_off(k);
                                    if !ur.is_empty() {
                                        sparse_axpy_4way(ur, uv, -zk, w);
                                    }
                                }
                            }
                            if c0 > 0 && zs.iter().any(|&v| v != 0.0) {
                                let cols = core::array::from_fn(|j| {
                                    let b = (c0 + j) * hs;
                                    &blk[b..b + c0]
                                });
                                dense_axpy_k_cols::<4>(&mut w[s0..s0 + c0], cols, zs.map(|v| -v));
                            }
                            c_end = c0;
                        }
                    }
                    for c in (0..c_end).rev() {
                        let (k, b) = (s0 + c, c * hs);
                        let zk = w[k] / blk[b + c];
                        w[k] = zk;
                        if zk != 0.0 {
                            if c > 0 {
                                dense_axpy_k_cols::<1>(&mut w[s0..s0 + c], [&blk[b..b + c]], [-zk]);
                            }
                            let (ur, uv) = self.u_off(k);
                            if !ur.is_empty() {
                                sparse_axpy_4way(ur, uv, -zk, w);
                            }
                        }
                    }
                }
            },
        );
    }

    #[inline(never)]
    fn solve_lu_t_in_place(&self, w: &mut [f64], tail_scratch: &mut [f64]) {
        with_fma(
            #[inline(always)]
            || {
                for s in 0..self.n_sup {
                    let (s0, ns, hs, blk, _) = self.sup_parts(s);
                    for c in 0..ns {
                        let (k, b) = (s0 + c, c * hs);
                        let mut sum = w[k];
                        let (ur, uv) = self.u_off(k);
                        if !ur.is_empty() {
                            sum -= sparse_dot_4way(ur, uv, w);
                        }
                        if c > 0 {
                            sum -= dense_dot_4way(&blk[b..b + c], &w[s0..s0 + c]);
                        }
                        w[k] = sum / blk[b + c];
                    }
                }
                for s in (0..self.n_sup).rev() {
                    let (s0, ns, hs, blk, off) = self.sup_parts(s);
                    let (s1, ms) = (s0 + ns, off.len());
                    match ns {
                        1 => {
                            if ms > 0 {
                                w[s0] -= sparse_dot_4way(off, &blk[1..hs], w);
                            }
                        }
                        2 => solve_lt_fixed::<2>(blk, hs, off, s0, w),
                        3 => solve_lt_fixed::<3>(blk, hs, off, s0, w),
                        4 => solve_lt_fixed::<4>(blk, hs, off, s0, w),
                        5 => solve_lt_fixed::<5>(blk, hs, off, s0, w),
                        6 => solve_lt_fixed::<6>(blk, hs, off, s0, w),
                        7 => solve_lt_fixed::<7>(blk, hs, off, s0, w),
                        8 => solve_lt_fixed::<8>(blk, hs, off, s0, w),
                        _ => {
                            let (wh, wt) = w.split_at_mut(s1);
                            let y_sup = &mut wh[s0..s1];
                            if ms > 0 {
                                let tail: &[f64] = if let Some(r0) = contiguous_tail_start(off, s1)
                                {
                                    &wt[r0 - s1..r0 - s1 + ms]
                                } else {
                                    let sc = &mut tail_scratch[..ms];
                                    for (d, &r) in sc.iter_mut().zip(off) {
                                        *d = wt[r as usize - s1];
                                    }
                                    sc
                                };
                                let mut c = 0_usize;
                                while c + 4 <= ns {
                                    let cs = core::array::from_fn(|j| {
                                        &blk[(c + j) * hs + ns..(c + j) * hs + hs]
                                    });
                                    let dots = gemv_t_k_cols::<4>(tail, cs);
                                    for (yc, d) in y_sup[c..c + 4].iter_mut().zip(dots) {
                                        *yc -= d;
                                    }
                                    c += 4;
                                }
                                match ns - c {
                                    3 => {
                                        let cs = core::array::from_fn(|j| {
                                            &blk[(c + j) * hs + ns..(c + j) * hs + hs]
                                        });
                                        let dots = gemv_t_k_cols::<3>(tail, cs);
                                        for (yc, d) in y_sup[c..c + 3].iter_mut().zip(dots) {
                                            *yc -= d;
                                        }
                                    }
                                    2 => {
                                        let cs = core::array::from_fn(|j| {
                                            &blk[(c + j) * hs + ns..(c + j) * hs + hs]
                                        });
                                        let dots = gemv_t_k_cols::<2>(tail, cs);
                                        y_sup[c] -= dots[0];
                                        y_sup[c + 1] -= dots[1];
                                    }
                                    1 => {
                                        y_sup[c] -=
                                            dense_dot_4way(&blk[c * hs + ns..c * hs + hs], tail);
                                    }
                                    _ => {}
                                }
                            }
                            for c in (0..ns - 1).rev() {
                                let col = &blk[c * hs + c + 1..c * hs + ns];
                                y_sup[c] -= dense_dot_4way(col, &y_sup[c + 1..ns]);
                            }
                        }
                    }
                }
            },
        );
    }

    #[inline(never)]
    fn solve_lu_strip_in_place<const R: usize>(&self, w: &mut [[f64; R]]) {
        with_fma(
            #[inline(always)]
            || {
                for s in 0..self.n_sup {
                    let (s0, ns, hs, blk, off) = self.sup_parts(s);
                    let ms = off.len();
                    for c in 0..ns {
                        let yc = w[s0 + c];
                        if c + 1 < ns && row_has_nz(&yc) {
                            for (o, &l) in blk[c * hs + c + 1..c * hs + ns].iter().enumerate() {
                                if l != 0.0 {
                                    strip_axpy(&mut w[s0 + c + 1 + o], &yc, -l);
                                }
                            }
                        }
                    }
                    if ms > 0 {
                        let mut c = 0_usize;
                        while c + 4 <= ns {
                            let ys: [[f64; R]; 4] = core::array::from_fn(|j| w[s0 + c + j]);
                            if ys.iter().any(row_has_nz) {
                                let cs: [&[f64]; 4] = core::array::from_fn(|j| {
                                    &blk[(c + j) * hs + ns..(c + j) * hs + hs]
                                });
                                for (i, &r) in off.iter().enumerate() {
                                    let dst = &mut w[r as usize];
                                    let nl = [-cs[0][i], -cs[1][i], -cs[2][i], -cs[3][i]];
                                    for l in 0..R {
                                        for (y, &v) in ys.iter().zip(&nl) {
                                            dst[l] = v.mul_add(y[l], dst[l]);
                                        }
                                    }
                                }
                            }
                            c += 4;
                        }
                        while c < ns {
                            let yc = w[s0 + c];
                            if row_has_nz(&yc) {
                                for (&r, &l) in off.iter().zip(&blk[c * hs + ns..c * hs + hs]) {
                                    if l != 0.0 {
                                        strip_axpy(&mut w[r as usize], &yc, -l);
                                    }
                                }
                            }
                            c += 1;
                        }
                    }
                }
                for s in (0..self.n_sup).rev() {
                    let (s0, ns, hs, blk, _) = self.sup_parts(s);
                    for c in (0..ns).rev() {
                        let (k, b) = (s0 + c, c * hs);
                        let diag = blk[b + c];
                        let zk = w[k].map(|v| v / diag);
                        w[k] = zk;
                        if row_has_nz(&zk) {
                            for (r, &u) in blk[b..b + c].iter().enumerate() {
                                if u != 0.0 {
                                    strip_axpy(&mut w[s0 + r], &zk, -u);
                                }
                            }
                            let (ur, uv) = self.u_off(k);
                            for (&j, &u) in ur.iter().zip(uv) {
                                strip_axpy(&mut w[j as usize], &zk, -u);
                            }
                        }
                    }
                }
            },
        );
    }

    #[cold]
    #[inline(never)]
    fn try_solve_common_shift<const TRANSPOSE: bool>(
        &self,
        rhs: RhsSource<'_>,
        w: &mut [f64],
        tail_scratch: &mut [f64],
    ) -> bool {
        let (in_perm, out_perm) = self.perms::<TRANSPOSE>();
        let (mut min_e, mut max_e) = (i64::MAX, i64::MIN);
        for &orig in in_perm {
            let v = rhs_at(rhs, orig);
            if v != 0.0 {
                let eff = i64::from(pow2_exponent(v)) + i64::from(self.exp_at(orig, TRANSPOSE));
                min_e = min_e.min(eff);
                max_e = max_e.max(eff);
            }
        }
        if max_e == i64::MIN {
            w.fill(0.0);
            return true;
        }
        if max_e - min_e >= 53 {
            return false;
        }
        let shift = -((min_e + max_e).div_euclid(2));
        for (dst, &orig) in w.iter_mut().zip(in_perm) {
            let v = rhs_at(rhs, orig);
            *dst = if v == 0.0 {
                0.0
            } else {
                scale_by_pow2_exp(v, (i64::from(self.exp_at(orig, TRANSPOSE)) + shift) as i32)
            };
        }
        self.solve_lu_dispatch::<TRANSPOSE>(w, tail_scratch);
        if !w
            .iter()
            .all(|&v| v == 0.0 || (SAFE_INTERMEDIATE_LO..=SAFE_INTERMEDIATE_HI).contains(&v.abs()))
        {
            return false;
        }
        let mut any_nz = false;
        for (slot, &dest) in w.iter_mut().zip(out_perm) {
            let v = *slot;
            if v == 0.0 {
                continue;
            }
            let rshift = i64::from(self.exp_at(dest, !TRANSPOSE)) - shift;
            if rshift > 2098 {
                return false;
            }
            let r = if rshift < -2098 {
                0.0_f64.copysign(v)
            } else {
                scale_by_pow2_exp(v, rshift as i32)
            };
            if !r.is_finite() {
                return false;
            }
            *slot = r;
            any_nz |= r != 0.0;
        }
        any_nz
    }

    #[cold]
    #[inline(never)]
    fn solve_wide_in_workspace<const TRANSPOSE: bool>(
        &self,
        rhs: RhsSource<'_>,
        wm: &mut [f64],
        we: &mut [i64],
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        let (in_perm, out_perm) = self.perms::<TRANSPOSE>();
        for (k, &orig) in in_perm.iter().enumerate() {
            (wm[k], we[k]) = sf_norm(rhs_at(rhs, orig), i64::from(self.exp_at(orig, TRANSPOSE)));
        }
        if TRANSPOSE {
            for s in 0..self.n_sup {
                let (s0, ns, hs, blk, _) = self.sup_parts(s);
                for c in 0..ns {
                    let (k, b) = (s0 + c, c * hs);
                    let (ur, uv) = self.u_off(k);
                    let mut acc = sf_sub_slice(ur, uv, (wm[k], we[k]), wm, we);
                    for (r, &v) in blk[b..b + c].iter().enumerate() {
                        acc = sf_sub_prod(acc.0, acc.1, v, wm[s0 + r], we[s0 + r]);
                    }
                    (wm[k], we[k]) = sf_div_f64(acc.0, acc.1, blk[b + c]);
                }
            }
            for s in (0..self.n_sup).rev() {
                let (s0, ns, hs, blk, off) = self.sup_parts(s);
                for c in (0..ns).rev() {
                    let (k, b) = (s0 + c, c * hs);
                    let mut acc = (wm[k], we[k]);
                    for r in (c + 1)..ns {
                        acc = sf_sub_prod(acc.0, acc.1, blk[b + r], wm[s0 + r], we[s0 + r]);
                    }
                    (wm[k], we[k]) = sf_sub_slice(off, &blk[b + ns..b + hs], acc, wm, we);
                }
            }
        } else {
            for s in 0..self.n_sup {
                let (s0, ns, hs, blk, off) = self.sup_parts(s);
                for c in 0..ns {
                    let y = (wm[s0 + c], we[s0 + c]);
                    if y.0 != 0.0 {
                        let b = c * hs;
                        for r in (c + 1)..ns {
                            let ii = s0 + r;
                            (wm[ii], we[ii]) = sf_sub_prod(wm[ii], we[ii], blk[b + r], y.0, y.1);
                        }
                        sf_scatter_slice(off, &blk[b + ns..b + hs], y, wm, we);
                    }
                }
            }
            for s in (0..self.n_sup).rev() {
                let (s0, ns, hs, blk, _) = self.sup_parts(s);
                for c in (0..ns).rev() {
                    let (k, b) = (s0 + c, c * hs);
                    let z = sf_div_f64(wm[k], we[k], blk[b + c]);
                    (wm[k], we[k]) = z;
                    if z.0 != 0.0 {
                        for (r, &v) in blk[b..b + c].iter().enumerate() {
                            let j = s0 + r;
                            (wm[j], we[j]) = sf_sub_prod(wm[j], we[j], v, z.0, z.1);
                        }
                        let (ur, uv) = self.u_off(k);
                        sf_scatter_slice(ur, uv, z, wm, we);
                    }
                }
            }
        }
        let mut any_nz = false;
        for k in 0..n {
            wm[k] = sf_restore(
                wm[k],
                we[k],
                i64::from(self.exp_at(out_perm[k], !TRANSPOSE)),
            )?;
            any_nz |= wm[k] != 0.0;
        }
        if !any_nz {
            return Err(Error::NumericalInstability {
                detail: "SparseLu solution underflowed completely to zero for nonzero RHS"
                    .to_owned(),
            });
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn solve_scaled_col<const TRANSPOSE: bool>(
        &self,
        src: RhsSource<'_>,
        w: &mut [f64],
        mut rest: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        let ok = {
            let (ts, _) = rest.reborrow().try_alloc::<f64>(n)?;
            self.try_solve_common_shift::<TRANSPOSE>(src, w, ts)
        };
        if !ok {
            let (w_exp, _) = rest.try_alloc::<i64>(n)?;
            self.solve_wide_in_workspace::<TRANSPOSE>(src, w, w_exp)?;
        }
        Ok(())
    }

    fn solve_single_impl<const TRANSPOSE: bool>(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.ensure_valid()?;
        let n = self.symbolic.inner.n;
        check_dim(rhs.len(), n, "SparseLu right-hand side length")?;
        check_dim(out.len(), n, "SparseLu output buffer length")?;
        if n == 0 {
            return Ok(());
        }
        let (all_zero, rhs_wide) = classify_rhs_slice(rhs)?;
        if all_zero {
            out.fill(0.0);
            return Ok(());
        }

        let frame = ws.try_scope(self.solve_workspace_bytes()?)?;
        let (w, mut rest) = frame.try_alloc::<f64>(n)?;
        let (in_perm, out_perm) = self.perms::<TRANSPOSE>();
        if !(self.scaled || rhs_wide) {
            for (dst, &orig) in w.iter_mut().zip(in_perm) {
                *dst = rhs[orig];
            }
            {
                let (ts, _) = rest.reborrow().try_alloc::<f64>(n)?;
                self.solve_lu_dispatch::<TRANSPOSE>(w, ts);
            }
            let (nf, nz) = w.iter().fold((false, false), |(nf, nz), &v| {
                let b = v.to_bits() & (u64::MAX >> 1);
                (nf | ((b >> 52) == 0x7ff), nz | (b != 0))
            });
            if nf || !nz {
                let (w_exp, _) = rest.try_alloc::<i64>(n)?;
                self.solve_wide_in_workspace::<TRANSPOSE>(RhsSource::Slice(rhs), w, w_exp)?;
            }
        } else {
            self.solve_scaled_col::<TRANSPOSE>(RhsSource::Slice(rhs), w, rest)?;
        }
        for (&val, &dest) in w.iter().zip(out_perm) {
            out[dest] = val;
        }
        Ok(())
    }

    fn solve_owned_impl<const TRANSPOSE: bool>(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        self.ensure_valid()?;
        let n = self.dim();
        check_dim(rhs.len(), n, "SparseLu right-hand side length")?;
        validate_finite_slice(rhs, "rhs")?;
        let mut out = filled_vec(n, 0.0_f64)?;
        with_tls_workspace(|ws| self.solve_single_impl::<TRANSPOSE>(rhs, &mut out, ws))?;
        Ok(out)
    }

    /// Solve $A x = b$ for a single right-hand side `rhs`, returning an owned `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Propagates all validation, allocation, and numerical errors from [`Self::solve_into`].
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        self.solve_owned_impl::<false>(rhs)
    }

    /// Solve $A^\top x = b$ for a single right-hand side `rhs`, returning an owned `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Propagates all validation, allocation, and numerical errors from
    /// [`Self::solve_transpose_into`].
    pub fn solve_transpose(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        self.solve_owned_impl::<true>(rhs)
    }

    /// Solve $A X = B$ for multiple right-hand sides `rhs` ($n \times k$), returning an owned
    /// column-major [`Mat<f64>`].
    ///
    /// # Errors
    ///
    /// Propagates all validation, allocation, and numerical errors from [`Self::solve_mat_into`].
    pub fn solve_mat(&self, rhs: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.ensure_valid()?;
        let n = self.dim();
        check_dim(
            rhs.nrows(),
            n,
            "SparseLu::solve_mat right-hand side row count",
        )?;
        validate_finite_mat_named("rhs", rhs)?;
        let mut out = Mat::try_zeros(n, rhs.ncols())?;
        with_tls_workspace(|ws| self.solve_mat_into(rhs, out.as_mut(), ws))?;
        Ok(out)
    }

    /// Solve $A x = b$ into `out` using `ws` (`0` heap allocations once sized by
    /// [`super::SymbolicSparseLu::solve_workspace_bytes`]). Leaves `out` unmodified on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if invalidated, [`Error::DimensionMismatch`],
    /// [`Error::NonFiniteInput`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_into(&self, rhs: &[f64], out: &mut [f64], ws: &mut Workspace) -> Result<()> {
        self.solve_single_impl::<false>(rhs, out, ws)
    }

    /// Solve $A^\top x = b$ into `out` using `ws` (`0` heap allocations once sized by
    /// [`super::SymbolicSparseLu::solve_workspace_bytes`]). Leaves `out` unmodified on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if invalidated, [`Error::DimensionMismatch`],
    /// [`Error::NonFiniteInput`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_transpose_into(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut Workspace,
    ) -> Result<()> {
        self.solve_single_impl::<true>(rhs, out, ws)
    }

    /// Solve $A X = B$ across strided [`MatRef`] / [`MatMut`] layouts into `out` using `ws` (`0`
    /// heap allocations once sized by [`super::SymbolicSparseLu::solve_mat_workspace_bytes`]).
    /// Stages all columns in `ws` before committing so `out` is unmodified on any error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if invalidated, [`Error::DimensionMismatch`],
    /// [`Error::NonFiniteInput`], [`Error::AllocationFailed`], or [`Error::NumericalInstability`].
    pub fn solve_mat_into(
        &self,
        rhs: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.ensure_valid()?;
        let (n, nrhs) = (self.symbolic.inner.n, rhs.ncols());
        check_dim(
            rhs.nrows(),
            n,
            "SparseLu::solve_mat_into right-hand side row count",
        )?;
        check_dim(out.nrows(), n, "SparseLu::solve_mat_into output row count")?;
        check_dim(
            out.ncols(),
            nrhs,
            "SparseLu::solve_mat_into output column count",
        )?;
        validate_finite_mat_named("rhs", rhs)?;
        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        let frame = ws.try_scope(self.solve_mat_workspace_bytes(nrhs)?)?;
        let (w_all, frame) = frame.try_alloc::<f64>(n * nrhs)?;
        let (w_mant, mut rest) = frame.try_alloc::<f64>(n)?;

        let mut off = 0_usize;
        while nrhs - off >= 8 {
            let s = &mut w_all[off * n..(off + 8) * n];
            self.solve_rhs_strip::<8>(rhs, off, s, w_mant, rest.reborrow())?;
            off += 8;
        }
        if nrhs - off >= 4 {
            let s = &mut w_all[off * n..(off + 4) * n];
            self.solve_rhs_strip::<4>(rhs, off, s, w_mant, rest.reborrow())?;
            off += 4;
        }
        while off < nrhs {
            let s = &mut w_all[off * n..(off + 1) * n];
            self.solve_rhs_strip::<1>(rhs, off, s, w_mant, rest.reborrow())?;
            off += 1;
        }
        off = 0;
        while nrhs - off >= 8 {
            self.commit_rhs_strip::<8>(&w_all[off * n..(off + 8) * n], &mut out, off);
            off += 8;
        }
        if nrhs - off >= 4 {
            self.commit_rhs_strip::<4>(&w_all[off * n..(off + 4) * n], &mut out, off);
            off += 4;
        }
        while off < nrhs {
            self.commit_rhs_strip::<1>(&w_all[off * n..(off + 1) * n], &mut out, off);
            off += 1;
        }
        Ok(())
    }

    fn solve_rhs_strip<const R: usize>(
        &self,
        rhs: MatRef<'_, f64>,
        col_off: usize,
        strip_flat: &mut [f64],
        w_mant: &mut [f64],
        mut rest: WorkspaceFrame<'_>,
    ) -> Result<()> {
        let n = self.symbolic.inner.n;
        let w_strip = strip_flat.as_chunks_mut::<R>().0;
        if !(self.scaled || strip_needs_scaling(rhs, col_off, R)) {
            self.load_permuted_strip::<R>(rhs, col_off, w_strip);
            self.solve_lu_strip_in_place::<R>(w_strip);
            for r in 0..R {
                let (nonfin, any_nz) = w_strip.iter().fold((false, false), |(nf, nz), row| {
                    let b = row[r].to_bits() & (u64::MAX >> 1);
                    (nf | ((b >> 52) == 0x7ff), nz | (b != 0))
                });
                if nonfin || (!any_nz && col_has_nonzero(rhs, col_off + r)) {
                    let (w_exp, _) = rest.reborrow().try_alloc::<i64>(n)?;
                    let src = RhsSource::MatCol(rhs, col_off + r);
                    self.solve_wide_in_workspace::<false>(src, w_mant, w_exp)?;
                    write_strip_col(w_strip, r, w_mant);
                }
            }
            return Ok(());
        }
        for r in 0..R {
            let col = col_off + r;
            if !col_has_nonzero(rhs, col) {
                for row in w_strip.iter_mut() {
                    row[r] = 0.0;
                }
                continue;
            }
            self.solve_scaled_col::<false>(RhsSource::MatCol(rhs, col), w_mant, rest.reborrow())?;
            write_strip_col(w_strip, r, w_mant);
        }
        Ok(())
    }

    #[inline(always)]
    fn load_permuted_strip<const R: usize>(
        &self,
        rhs: MatRef<'_, f64>,
        col_off: usize,
        w: &mut [[f64; R]],
    ) {
        let n = self.symbolic.inner.n;
        if let Some((d, cs)) = rhs.try_strided_col_major() {
            let cols: [&[f64]; R] =
                core::array::from_fn(|r| &d[(col_off + r) * cs..(col_off + r) * cs + n]);
            for (dst, &orig) in w.iter_mut().zip(&self.row_perm) {
                *dst = core::array::from_fn(|r| cols[r][orig]);
            }
        } else if let Some((d, rs)) = rhs.try_strided_row_major() {
            for (dst, &orig) in w.iter_mut().zip(&self.row_perm) {
                dst.copy_from_slice(&d[orig * rs + col_off..orig * rs + col_off + R]);
            }
        } else {
            for (dst, &orig) in w.iter_mut().zip(&self.row_perm) {
                *dst = core::array::from_fn(|r| rhs[(orig, col_off + r)]);
            }
        }
    }

    #[inline(always)]
    fn commit_rhs_strip<const R: usize>(
        &self,
        strip_flat: &[f64],
        out: &mut MatMut<'_, f64>,
        col_off: usize,
    ) {
        let sym = &*self.symbolic.inner;
        let w = strip_flat.as_chunks::<R>().0;
        if out.col_stride() == 1 {
            for (k, &orig_j) in sym.col_perm.iter().enumerate() {
                if let Some(row_dst) = out.row_slice_mut(orig_j, col_off, R) {
                    row_dst.copy_from_slice(&w[k]);
                }
            }
        } else if out.row_stride() == 1 {
            for (r, ()) in [(); R].into_iter().enumerate() {
                if let Some(col_dst) = out.col_slice_mut(0, col_off + r, sym.n) {
                    for (slot, &k) in col_dst.iter_mut().zip(&sym.col_inv_perm) {
                        *slot = w[k][r];
                    }
                }
            }
        } else {
            for (k, &orig_j) in sym.col_perm.iter().enumerate() {
                for (r, &val) in w[k].iter().enumerate() {
                    out[(orig_j, col_off + r)] = val;
                }
            }
        }
    }
}
