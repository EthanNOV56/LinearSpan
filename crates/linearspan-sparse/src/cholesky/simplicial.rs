//! Left-looking 4-column panel simplicial numeric Cholesky factorization (`factor_simplicial`)
//! with 256-bit `[f64; 4]` register-aligned updates on diagonally-dominant SPD matrices and
//! two-tier `PivotProbe` / `CertifiedColumn` / Higham §3.1 witness certification on general inputs.

use linearspan_blas::blas1::with_fma;
use linearspan_core::minor::PivotProbe;
use linearspan_core::{Error, Result};

use crate::neumaier_add;

use super::symbolic::{
    SymbolicInner, certify_scaled_diag_dominant, verify_suspect_simplicial_pivot,
};

#[allow(
    clippy::too_many_arguments,
    reason = "hot descendant update helper keeps panel offsets and slices unboxed in registers"
)]
#[inline(always)]
fn apply_desc<const W: usize, const WD: usize>(
    d0: usize,
    j0: usize,
    k1: usize,
    k2: usize,
    m_q: usize,
    off_rows_q: &[u32],
    l_col_ptr: &[usize],
    l_values: &[f64],
    work: &mut [[f64; 4]],
) {
    let tails: [&[f64]; WD] = std::array::from_fn(|c| {
        let start = l_col_ptr[d0 + c] + (WD - c);
        &l_values[start..start + m_q]
    });
    let rem_len = m_q - k1;
    let rows_rem = &off_rows_q[k1..m_q];
    let tails_rem: [&[f64]; WD] = std::array::from_fn(|c| &tails[c][k1..m_q]);

    if W == 1 || k2 - k1 == 1 {
        let t = (off_rows_q[k1] as usize) - j0;
        let a: [f64; WD] = std::array::from_fn(|c| tails[c][k1]);
        if rem_len >= 4 && (rows_rem[rem_len - 1] - rows_rem[0]) as usize + 1 == rem_len {
            let r0 = rows_rem[0] as usize;
            for (off, row_slot) in work[r0..r0 + rem_len].iter_mut().enumerate() {
                let mut acc = row_slot[t];
                for c in 0..WD {
                    acc = (-tails_rem[c][off]).mul_add(a[c], acc);
                }
                row_slot[t] = acc;
            }
        } else {
            for (off, &r_u32) in rows_rem.iter().enumerate() {
                let slot = &mut work[r_u32 as usize][t];
                let mut acc = *slot;
                for c in 0..WD {
                    acc = (-tails_rem[c][off]).mul_add(a[c], acc);
                }
                *slot = acc;
            }
        }
        return;
    }

    let mut m = [[0.0_f64; 4]; WD];
    for (idx, &row_u32) in off_rows_q[k1..k2].iter().enumerate() {
        let t = (row_u32 as usize) - j0;
        let pos = k1 + idx;
        for c in 0..WD {
            m[c][t] = tails[c][pos];
        }
    }

    if rem_len >= 4 && (rows_rem[rem_len - 1] - rows_rem[0]) as usize + 1 == rem_len {
        let r0 = rows_rem[0] as usize;
        for (off, slot) in work[r0..r0 + rem_len].iter_mut().enumerate() {
            let mut dst = *slot;
            for c in 0..WD {
                let v = tails_rem[c][off];
                for lane in 0..4 {
                    dst[lane] = (-v).mul_add(m[c][lane], dst[lane]);
                }
            }
            *slot = dst;
        }
    } else {
        for (off, &r_u32) in rows_rem.iter().enumerate() {
            let slot = &mut work[r_u32 as usize];
            let mut dst = *slot;
            for c in 0..WD {
                let v = tails_rem[c][off];
                for lane in 0..4 {
                    dst[lane] = (-v).mul_add(m[c][lane], dst[lane]);
                }
            }
            *slot = dst;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "const-generic W-column panel kernel borrows pre-split workspace slices inside with_fma"
)]
#[inline(always)]
fn factor_dom_panel<const W: usize>(
    sym: &SymbolicInner,
    p: usize,
    j0: usize,
    c_values: &[f64],
    l_values: &mut [f64],
    work: &mut [[f64; 4]],
    head: &mut [u32],
    next_pan: &mut [u32],
    cursor: &mut [u32],
) -> Result<()> {
    let j1 = j0 + W;
    for (offset, bounds) in sym.c_col_ptr[j0..=j1].windows(2).enumerate() {
        for pos in bounds[0]..bounds[1] {
            work[sym.c_row_idx[pos] as usize][offset] = c_values[pos];
        }
    }

    for col_in_p in j0..j1 {
        let mut q_u32 = head[col_in_p];
        head[col_in_p] = u32::MAX;
        while q_u32 != u32::MAX {
            let q = q_u32 as usize;
            q_u32 = next_pan[q];

            let d0 = sym.panels[q];
            let wd = sym.panels[q + 1] - d0;
            let m_q = (sym.l_col_ptr[d0 + 1] - sym.l_col_ptr[d0]) - wd;
            let off_q_start = sym.row_starts[d0] + wd;
            let off_rows_q = &sym.l_row_idx[off_q_start..off_q_start + m_q];

            let k1 = cursor[q] as usize;
            let mut k2 = k1 + 1;
            while k2 < m_q && (off_rows_q[k2] as usize) < j1 {
                k2 += 1;
            }

            match wd {
                4 => apply_desc::<W, 4>(
                    d0,
                    j0,
                    k1,
                    k2,
                    m_q,
                    off_rows_q,
                    &sym.l_col_ptr,
                    l_values,
                    work,
                ),
                3 => apply_desc::<W, 3>(
                    d0,
                    j0,
                    k1,
                    k2,
                    m_q,
                    off_rows_q,
                    &sym.l_col_ptr,
                    l_values,
                    work,
                ),
                2 => apply_desc::<W, 2>(
                    d0,
                    j0,
                    k1,
                    k2,
                    m_q,
                    off_rows_q,
                    &sym.l_col_ptr,
                    l_values,
                    work,
                ),
                _ => apply_desc::<W, 1>(
                    d0,
                    j0,
                    k1,
                    k2,
                    m_q,
                    off_rows_q,
                    &sym.l_col_ptr,
                    l_values,
                    work,
                ),
            }

            if k2 < m_q {
                cursor[q] = k2 as u32;
                let nr = off_rows_q[k2] as usize;
                next_pan[q] = head[nr];
                head[nr] = q as u32;
            }
        }
    }

    let col0_start = sym.l_col_ptr[j0];
    let panel_end = sym.l_col_ptr[j1];
    let m_p = (sym.l_col_ptr[j0 + 1] - col0_start) - W;
    let off_p_start = sym.row_starts[j0] + W;
    let off_rows_p = &sym.l_row_idx[off_p_start..off_p_start + m_p];

    if W == 1 {
        let d0 = work[j0][0];
        work[j0][0] = 0.0;
        if !(d0 > 0.0 && d0.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0,
                pivot_value: d0,
            });
        }
        let l00 = d0.sqrt();
        let inv0 = 1.0 / l00;
        let col0 = &mut l_values[col0_start..panel_end];
        col0[0] = l00;
        for (dst, &r_u32) in col0[1..].iter_mut().zip(off_rows_p) {
            let slot = &mut work[r_u32 as usize][0];
            let v = *slot;
            *slot = 0.0;
            *dst = v * inv0;
        }
        if m_p > 0 {
            cursor[p] = 0;
            let nr = off_rows_p[0] as usize;
            next_pan[p] = head[nr];
            head[nr] = p as u32;
        }
        return Ok(());
    }

    let mut diag_blk = [[0.0_f64; 4]; 4];
    for (c, col_blk) in diag_blk[..W].iter_mut().enumerate() {
        for (off, dst) in col_blk[c..W].iter_mut().enumerate() {
            *dst = work[j0 + c + off][c];
        }
        work[j0 + c] = [0.0; 4];
    }

    let panel_slice = &mut l_values[col0_start..panel_end];
    let (col0, rem1) = panel_slice.split_at_mut(W + m_p);
    let (col1, rem2) = rem1.split_at_mut((W - 1) + m_p);

    if W == 2 {
        let (h0, t0) = col0.split_at_mut(2);
        let (h1, t1) = col1.split_at_mut(1);
        for (i, &r_u32) in off_rows_p.iter().enumerate() {
            let v = std::mem::take(&mut work[r_u32 as usize]);
            t0[i] = v[0];
            t1[i] = v[1];
        }

        let d0 = diag_blk[0][0];
        if !(d0 > 0.0 && d0.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0,
                pivot_value: d0,
            });
        }
        let l00 = d0.sqrt();
        let inv0 = 1.0 / l00;
        let l10 = diag_blk[0][1] * inv0;
        h0[0] = l00;
        h0[1] = l10;
        for x0 in t0.iter_mut() {
            *x0 *= inv0;
        }

        let d1 = (-l10).mul_add(l10, diag_blk[1][1]);
        if !(d1 > 0.0 && d1.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0 + 1,
                pivot_value: d1,
            });
        }
        let l11 = d1.sqrt();
        let inv1 = 1.0 / l11;
        h1[0] = l11;
        for (x1, &x0) in t1.iter_mut().zip(t0.iter()) {
            *x1 = (-l10).mul_add(x0, *x1) * inv1;
        }
    } else if W == 3 {
        let col2 = rem2;
        let (h0, t0) = col0.split_at_mut(3);
        let (h1, t1) = col1.split_at_mut(2);
        let (h2, t2) = col2.split_at_mut(1);
        for (i, &r_u32) in off_rows_p.iter().enumerate() {
            let v = std::mem::take(&mut work[r_u32 as usize]);
            t0[i] = v[0];
            t1[i] = v[1];
            t2[i] = v[2];
        }

        let d0 = diag_blk[0][0];
        if !(d0 > 0.0 && d0.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0,
                pivot_value: d0,
            });
        }
        let l00 = d0.sqrt();
        let inv0 = 1.0 / l00;
        let l10 = diag_blk[0][1] * inv0;
        let l20 = diag_blk[0][2] * inv0;
        h0[0] = l00;
        h0[1] = l10;
        h0[2] = l20;
        for x0 in t0.iter_mut() {
            *x0 *= inv0;
        }

        let d1 = (-l10).mul_add(l10, diag_blk[1][1]);
        if !(d1 > 0.0 && d1.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0 + 1,
                pivot_value: d1,
            });
        }
        let l11 = d1.sqrt();
        let inv1 = 1.0 / l11;
        let l21 = (-l20).mul_add(l10, diag_blk[1][2]) * inv1;
        h1[0] = l11;
        h1[1] = l21;
        for (x1, &x0) in t1.iter_mut().zip(t0.iter()) {
            *x1 = (-l10).mul_add(x0, *x1) * inv1;
        }

        let d2 = (-l21).mul_add(l21, (-l20).mul_add(l20, diag_blk[2][2]));
        if !(d2 > 0.0 && d2.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0 + 2,
                pivot_value: d2,
            });
        }
        let l22 = d2.sqrt();
        let inv2 = 1.0 / l22;
        h2[0] = l22;
        for ((x2, &x0), &x1) in t2.iter_mut().zip(t0.iter()).zip(t1.iter()) {
            *x2 = (-l21).mul_add(x1, (-l20).mul_add(x0, *x2)) * inv2;
        }
    } else {
        let (col2, col3) = rem2.split_at_mut(2 + m_p);
        let (h0, t0) = col0.split_at_mut(4);
        let (h1, t1) = col1.split_at_mut(3);
        let (h2, t2) = col2.split_at_mut(2);
        let (h3, t3) = col3.split_at_mut(1);
        if m_p >= 4 && (off_rows_p[m_p - 1] - off_rows_p[0]) as usize + 1 == m_p {
            let r0 = off_rows_p[0] as usize;
            for (i, slot) in work[r0..r0 + m_p].iter_mut().enumerate() {
                let v = std::mem::take(slot);
                t0[i] = v[0];
                t1[i] = v[1];
                t2[i] = v[2];
                t3[i] = v[3];
            }
        } else {
            for (i, &r_u32) in off_rows_p.iter().enumerate() {
                let v = std::mem::take(&mut work[r_u32 as usize]);
                t0[i] = v[0];
                t1[i] = v[1];
                t2[i] = v[2];
                t3[i] = v[3];
            }
        }

        let d0 = diag_blk[0][0];
        if !(d0 > 0.0 && d0.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0,
                pivot_value: d0,
            });
        }
        let l00 = d0.sqrt();
        let inv0 = 1.0 / l00;
        let l10 = diag_blk[0][1] * inv0;
        let l20 = diag_blk[0][2] * inv0;
        let l30 = diag_blk[0][3] * inv0;
        h0[0] = l00;
        h0[1] = l10;
        h0[2] = l20;
        h0[3] = l30;
        for x0 in t0.iter_mut() {
            *x0 *= inv0;
        }

        let d1 = (-l10).mul_add(l10, diag_blk[1][1]);
        if !(d1 > 0.0 && d1.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0 + 1,
                pivot_value: d1,
            });
        }
        let l11 = d1.sqrt();
        let inv1 = 1.0 / l11;
        let l21 = (-l20).mul_add(l10, diag_blk[1][2]) * inv1;
        let l31 = (-l30).mul_add(l10, diag_blk[1][3]) * inv1;
        h1[0] = l11;
        h1[1] = l21;
        h1[2] = l31;
        for (x1, &x0) in t1.iter_mut().zip(t0.iter()) {
            *x1 = (-l10).mul_add(x0, *x1) * inv1;
        }

        let d2 = (-l21).mul_add(l21, (-l20).mul_add(l20, diag_blk[2][2]));
        if !(d2 > 0.0 && d2.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0 + 2,
                pivot_value: d2,
            });
        }
        let l22 = d2.sqrt();
        let inv2 = 1.0 / l22;
        let l32 = (-l31).mul_add(l21, (-l30).mul_add(l20, diag_blk[2][3])) * inv2;
        h2[0] = l22;
        h2[1] = l32;
        for ((x2, &x0), &x1) in t2.iter_mut().zip(t0.iter()).zip(t1.iter()) {
            *x2 = (-l21).mul_add(x1, (-l20).mul_add(x0, *x2)) * inv2;
        }

        let d3 = (-l32).mul_add(
            l32,
            (-l31).mul_add(l31, (-l30).mul_add(l30, diag_blk[3][3])),
        );
        if !(d3 > 0.0 && d3.is_finite()) {
            return Err(Error::NotPositiveDefinite {
                pivot_index: j0 + 3,
                pivot_value: d3,
            });
        }
        let l33 = d3.sqrt();
        let inv3 = 1.0 / l33;
        h3[0] = l33;
        for (((x3, &x0), &x1), &x2) in t3.iter_mut().zip(t0.iter()).zip(t1.iter()).zip(t2.iter()) {
            *x3 = (-l32).mul_add(x2, (-l31).mul_add(x1, (-l30).mul_add(x0, *x3))) * inv3;
        }
    }

    if m_p > 0 {
        cursor[p] = 0;
        let nr = off_rows_p[0] as usize;
        next_pan[p] = head[nr];
        head[nr] = p as u32;
    }
    Ok(())
}

/// Execute left-looking simplicial numeric Cholesky factorization, dispatching tight per-regime
/// `with_fma` closures so LLVM always inlines into `#[target_feature(enable = "avx2,fma")]`.
#[allow(
    clippy::too_many_arguments,
    reason = "numeric simplicial driver borrows disjoint factor and workspace buffers"
)]
pub(crate) fn factor_simplicial(
    sym: &SymbolicInner,
    l_values: &mut [f64],
    fused: &mut bool,
    scaled: bool,
    scale_exps: &[i32],
    probes: &mut Vec<PivotProbe>,
    c_values: &[f64],
    orig_diag: &[f64],
    work_flat: &mut [f64],
    meta: &mut [u32],
) -> Result<f64> {
    let n = sym.n;
    if n == 0 {
        return Ok(0.0);
    }

    let diag_dominant = certify_scaled_diag_dominant(
        n,
        &sym.c_col_ptr,
        &sym.c_row_idx,
        c_values,
        orig_diag,
        &mut l_values[..n],
    );

    if diag_dominant {
        let n_panels = sym.panels.len().saturating_sub(1);
        let (head, rest_meta) = meta.split_at_mut(n);
        let (next_pan, cursor) = rest_meta.split_at_mut(n_panels);
        head.fill(u32::MAX);
        let work = &mut work_flat.as_chunks_mut::<4>().0[..n];

        with_fma(
            #[inline(always)]
            || -> Result<()> {
                for p in 0..n_panels {
                    let j0 = sym.panels[p];
                    match sym.panels[p + 1] - j0 {
                        4 => factor_dom_panel::<4>(
                            sym, p, j0, c_values, l_values, work, head, next_pan, cursor,
                        ),
                        3 => factor_dom_panel::<3>(
                            sym, p, j0, c_values, l_values, work, head, next_pan, cursor,
                        ),
                        2 => factor_dom_panel::<2>(
                            sym, p, j0, c_values, l_values, work, head, next_pan, cursor,
                        ),
                        _ => factor_dom_panel::<1>(
                            sym, p, j0, c_values, l_values, work, head, next_pan, cursor,
                        ),
                    }?;
                }
                Ok(())
            },
        )?;
    } else {
        probes.clear();
        probes.resize(n, PivotProbe::default());
        let (head, rest_meta) = meta.split_at_mut(n);
        let (next_col, cursor) = rest_meta.split_at_mut(n);
        head.fill(u32::MAX);
        let x = &mut work_flat[..n];
        let relative_roundoff = n.max(4) as f64 * f64::EPSILON;

        with_fma(
            #[inline(always)]
            || -> Result<()> {
                let get = |i: usize, j: usize| {
                    let (hi, lo) = (i.max(j), i.min(j));
                    let target = hi as u32;
                    (sym.c_col_ptr[lo]..sym.c_col_ptr[lo + 1])
                        .find(|&pos| sym.c_row_idx[pos] == target)
                        .map_or(0.0, |pos| c_values[pos])
                };

                for k in 0..n {
                    for pos in sym.c_col_ptr[k]..sym.c_col_ptr[k + 1] {
                        x[sym.c_row_idx[pos] as usize] = c_values[pos];
                    }

                    let mut probe_k = PivotProbe::default();
                    let mut j_u32 = head[k];
                    head[k] = u32::MAX;
                    while j_u32 != u32::MAX {
                        let j = j_u32 as usize;
                        j_u32 = next_col[j];

                        let start_j = sym.l_col_ptr[j];
                        let col_len_j = sym.l_col_ptr[j + 1] - start_j;
                        let r_start_j = sym.row_starts[j];
                        let rows_j = &sym.l_row_idx[r_start_j..r_start_j + col_len_j];
                        let vals_j = &l_values[start_j..start_j + col_len_j];

                        let pos = cursor[j] as usize;
                        let l_kj = vals_j[pos];
                        probe_k.add(l_kj, probes[j]);
                        for (&r_u32, &v) in rows_j[pos..].iter().zip(&vals_j[pos..]) {
                            let slot = &mut x[r_u32 as usize];
                            *slot = (-l_kj).mul_add(v, *slot);
                        }

                        let next_pos = pos + 1;
                        if next_pos < col_len_j {
                            cursor[j] = next_pos as u32;
                            let nr = rows_j[next_pos] as usize;
                            next_col[j] = head[nr];
                            head[nr] = j as u32;
                        }
                    }

                    let d = x[k];
                    x[k] = 0.0;
                    if !d.is_finite() {
                        if d.is_sign_negative() {
                            return Err(Error::NotPositiveDefinite {
                                pivot_index: k,
                                pivot_value: d,
                            });
                        }
                        return Err(Error::NumericalInstability {
                            detail: format!("Cholesky pivot overflowed or became NaN at step {k}"),
                        });
                    }

                    let diag_k = orig_diag[k];
                    let roundoff = relative_roundoff * diag_k;
                    if d <= roundoff {
                        *fused = true;
                    }
                    let mut l_kk = if d > 0.0 { d.sqrt() } else { 0.0 };
                    let base_probe = probe_k;
                    let mut state = base_probe;
                    let check_pivot = if d <= roundoff { 0.0 } else { l_kk };
                    state.finish(diag_k, check_pivot);

                    let col_certified = if state.suspect() {
                        verify_suspect_simplicial_pivot(
                            sym,
                            &l_values[..sym.l_col_ptr[k]],
                            k,
                            d,
                            diag_k,
                            l_kk,
                            check_pivot,
                            scaled,
                            scale_exps,
                            c_values,
                            base_probe,
                            &mut state,
                        )?
                    } else {
                        None
                    };

                    let start_k = sym.l_col_ptr[k];
                    let col_len_k = sym.l_col_ptr[k + 1] - start_k;
                    let r_start_k = sym.row_starts[k];
                    let rows_k = &sym.l_row_idx[r_start_k..r_start_k + col_len_k];

                    if let Some(cert_col) = col_certified {
                        *fused = true;
                        l_kk = cert_col.diagonal();
                        for &r_u32 in &rows_k[1..] {
                            x[r_u32 as usize] = 0.0;
                        }
                        l_values[start_k] = l_kk;
                        for (off, &r_u32) in rows_k[1..].iter().enumerate() {
                            l_values[start_k + 1 + off] = cert_col.edge(r_u32 as usize, get)?;
                        }
                    } else {
                        l_values[start_k] = l_kk;
                        for (off, &r_u32) in rows_k[1..].iter().enumerate() {
                            let slot = &mut x[r_u32 as usize];
                            let val = *slot;
                            *slot = 0.0;
                            let quot = val / l_kk;
                            if !quot.is_finite() {
                                return Err(Error::NumericalInstability {
                                    detail: format!(
                                        "non-finite off-diagonal Cholesky factor entry at ({r_u32}, {k})"
                                    ),
                                });
                            }
                            l_values[start_k + 1 + off] = quot;
                        }
                    }

                    probes[k] = state;
                    if col_len_k > 1 {
                        cursor[k] = 1;
                        let nr = rows_k[1] as usize;
                        next_col[k] = head[nr];
                        head[nr] = k as u32;
                    }
                }
                Ok(())
            },
        )?;
    }

    let mut sum_ln_diag = 0.0_f64;
    let mut comp_ln_diag = 0.0_f64;
    for &col_start in &sym.l_col_ptr[..n] {
        neumaier_add(
            &mut sum_ln_diag,
            &mut comp_ln_diag,
            l_values[col_start].ln(),
        );
    }
    let scale_log_shift = if scaled {
        let sum: f64 = scale_exps.iter().map(|&e| f64::from(e)).sum();
        -2.0 * core::f64::consts::LN_2 * sum
    } else {
        0.0
    };
    Ok(2.0 * (sum_ln_diag + comp_ln_diag) + scale_log_shift)
}
