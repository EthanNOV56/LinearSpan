//! Cache-line aligned multi-RHS triangular substitution (`solve_mat` and `solve_mat_into`)
//! for [`SparseCholesky`].
//!
//! Permuted right-hand sides are staged in 64-byte aligned row-major strips of width
//! $R \in \{16, 8, 4, 2, 1\}$ (`8 * sizeof(f64) == 64` bytes, `16 * sizeof(f64) == 128` bytes =
//! exact cache lines per row) so each traversal of the Cholesky factor $L$ and $L^\top$ streams
//! indices and values once across up to 16 right-hand sides with direct closure-free vector loops
//! compiled inside `with_fma` (`AVX2 + FMA` when available, pure-safe scalar fallback otherwise).

use crate::equilibration::{checked_solution, common_shift, needs_scaling};
use linearspan_blas::blas1::with_fma;
use linearspan_core::norm::scale_by_pow2_exp;
use linearspan_core::{Error, Mat, MatMut, MatRef, Result, Workspace, validate_finite_mat_named};

use super::{Panel, SparseCholesky, subtract_product};

impl<const W: usize> Panel<'_, W> {
    #[inline(always)]
    fn forward_rhs<const R: usize, const FUSED: bool>(
        &self,
        x: &mut [[f64; R]],
        j: usize,
    ) -> Result<()> {
        let mut y = [[0.0_f64; R]; W];
        y.copy_from_slice(&x[j..j + W]);
        for k in 0..W {
            let diag = self.cols[k][0];
            for slot in &mut y[k] {
                let prev = *slot;
                let quotient = prev / diag;
                if FUSED && quotient == 0.0 && prev != 0.0 {
                    return Err(Error::NumericalInstability {
                        detail: "sparse triangular division underflowed".to_owned(),
                    });
                }
                *slot = quotient;
            }
            for m in k + 1..W {
                let l_mk = self.cols[k][m - k];
                let y_k = y[k];
                for (dst, &yk_r) in y[m].iter_mut().zip(&y_k) {
                    *dst = subtract_product::<FUSED>(*dst, l_mk, yk_r);
                }
            }
        }
        x[j..j + W].copy_from_slice(&y);

        let n_rows = self.rows.len();
        if n_rows == 0 {
            return Ok(());
        }
        let tails = self.tails();

        if W == 1 {
            let y0 = y[0];
            let vals0 = tails[0];
            let (row_chunks, rem_rows) = self.rows.as_chunks::<4>();
            let (val_chunks, rem_vals) = vals0.as_chunks::<4>();
            for (r_idx, v_blk) in row_chunks.iter().zip(val_chunks) {
                for u in 0..4 {
                    let dst = &mut x[r_idx[u]];
                    let v0 = v_blk[u];
                    for r in 0..R {
                        dst[r] = subtract_product::<FUSED>(dst[r], v0, y0[r]);
                    }
                }
            }
            for (&row, &v0) in rem_rows.iter().zip(rem_vals) {
                let dst = &mut x[row];
                for r in 0..R {
                    dst[r] = subtract_product::<FUSED>(dst[r], v0, y0[r]);
                }
            }
            return Ok(());
        }

        if W >= 3 && n_rows >= 8 && self.rows[n_rows - 1] - self.rows[0] + 1 == n_rows {
            let dest = &mut x[self.rows[0]..self.rows[0] + n_rows];
            for (i, dst) in dest.iter_mut().enumerate() {
                let mut acc = *dst;
                for k in 0..W {
                    let v = tails[k][i];
                    for r in 0..R {
                        acc[r] = subtract_product::<FUSED>(acc[r], v, y[k][r]);
                    }
                }
                *dst = acc;
            }
            return Ok(());
        }

        for (i, &row) in self.rows.iter().enumerate() {
            let dst = &mut x[row];
            let mut acc = *dst;
            for k in 0..W {
                let v = tails[k][i];
                for r in 0..R {
                    acc[r] = subtract_product::<FUSED>(acc[r], v, y[k][r]);
                }
            }
            *dst = acc;
        }
        Ok(())
    }

    #[inline(always)]
    fn backward_rhs<const R: usize, const FUSED: bool>(
        &self,
        x: &mut [[f64; R]],
        j: usize,
    ) -> Result<()> {
        let mut y = [[0.0_f64; R]; W];
        y.copy_from_slice(&x[j..j + W]);

        let n_rows = self.rows.len();
        if n_rows > 0 {
            let tails = self.tails();
            if W == 1 {
                let mut y0 = y[0];
                let vals0 = tails[0];
                let (row_chunks, rem_rows) = self.rows.as_chunks::<4>();
                let (val_chunks, rem_vals) = vals0.as_chunks::<4>();
                for (r_idx, v_blk) in row_chunks.iter().zip(val_chunks) {
                    for u in 0..4 {
                        let x_row = x[r_idx[u]];
                        let v0 = v_blk[u];
                        for r in 0..R {
                            y0[r] = subtract_product::<FUSED>(y0[r], v0, x_row[r]);
                        }
                    }
                }
                for (&row, &v0) in rem_rows.iter().zip(rem_vals) {
                    let x_row = x[row];
                    for r in 0..R {
                        y0[r] = subtract_product::<FUSED>(y0[r], v0, x_row[r]);
                    }
                }
                y[0] = y0;
            } else if W >= 3 && n_rows >= 8 && self.rows[n_rows - 1] - self.rows[0] + 1 == n_rows {
                let src = &x[self.rows[0]..self.rows[0] + n_rows];
                for (i, x_row) in src.iter().enumerate() {
                    for k in 0..W {
                        let v = tails[k][i];
                        for r in 0..R {
                            y[k][r] = subtract_product::<FUSED>(y[k][r], v, x_row[r]);
                        }
                    }
                }
            } else {
                for (i, &row) in self.rows.iter().enumerate() {
                    let x_row = x[row];
                    for k in 0..W {
                        let v = tails[k][i];
                        for r in 0..R {
                            y[k][r] = subtract_product::<FUSED>(y[k][r], v, x_row[r]);
                        }
                    }
                }
            }
        }

        for k in (0..W).rev() {
            for m in k + 1..W {
                let l_mk = self.cols[k][m - k];
                let y_m = y[m];
                for (dst, &ym_r) in y[k].iter_mut().zip(&y_m) {
                    *dst = subtract_product::<FUSED>(*dst, l_mk, ym_r);
                }
            }
            let diag = self.cols[k][0];
            for slot in &mut y[k] {
                let prev = *slot;
                let quotient = prev / diag;
                if FUSED && quotient == 0.0 && prev != 0.0 {
                    return Err(Error::NumericalInstability {
                        detail: "sparse triangular division underflowed".to_owned(),
                    });
                }
                *slot = quotient;
            }
            x[j + k] = y[k];
        }
        Ok(())
    }
}

#[inline(always)]
fn col_magnitude_scales<const R: usize>(w: &[[f64; R]]) -> [f64; R] {
    let mut exps = [0_u32; R];
    for row in w {
        for r in 0..R {
            exps[r] = exps[r].max((row[r].abs().to_bits() >> 52) as u32);
        }
    }
    let mut scales = [0.0_f64; R];
    for r in 0..R {
        if exps[r] == 0 {
            let mut m = 0.0_f64;
            for row in w {
                m = m.max(row[r].abs());
            }
            scales[r] = m;
        } else {
            scales[r] = f64::from_bits(u64::from(exps[r]) << 52);
        }
    }
    scales
}

#[inline]
fn col_has_nonzero(rhs: MatRef<'_, f64>, col: usize) -> bool {
    let n = rhs.nrows();
    if let Some((data, cs)) = rhs.try_strided_col_major() {
        return data[col * cs..col * cs + n].iter().any(|&v| v != 0.0);
    }
    for i in 0..n {
        if rhs[(i, col)] != 0.0 {
            return true;
        }
    }
    false
}

impl SparseCholesky {
    /// Exact [`Workspace`] byte capacity required for zero-allocation [`Self::solve_mat_into`]
    /// with `nrhs` right-hand-side columns.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AllocationFailed`] if `self.len() * nrhs` or the aligned byte budget
    /// overflows `isize::MAX`.
    pub fn solve_mat_workspace_bytes(&self, nrhs: usize) -> Result<usize> {
        let n = self.len();
        let total = n.checked_mul(nrhs).ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
        let b_w = Workspace::bytes_for::<f64>(total)?;
        let b_retry = Workspace::bytes_for::<f64>(n.saturating_mul(2))?;
        let b_meta = Workspace::bytes_for::<u32>(nrhs)?;
        b_w.checked_add(b_retry)
            .and_then(|s| s.checked_add(b_meta))
            .and_then(|s| s.checked_add(b_meta))
            .ok_or(Error::AllocationFailed {
                bytes: usize::MAX,
                align: 64,
            })
    }

    /// Solve $A X = B$ for multiple right-hand sides `rhs` ($n \times k$), returning an owned
    /// column-major [`Mat<f64>`] $X$.
    ///
    /// # Errors
    ///
    /// Propagates all dimension, finiteness, allocation, and numerical errors from
    /// [`Self::solve_mat_into`].
    pub fn solve_mat(&self, rhs: MatRef<'_, f64>) -> Result<Mat<f64>> {
        self.ensure_valid()?;
        let n = self.len();
        if rhs.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky::solve_mat right-hand side row count".to_owned(),
                expected: n,
                actual: rhs.nrows(),
            });
        }
        validate_finite_mat_named("rhs", rhs)?;
        let mut out = Mat::try_zeros(n, rhs.ncols())?;
        let mut ws = Workspace::new();
        self.solve_mat_into(rhs, out.as_mut(), &mut ws)?;
        Ok(out)
    }

    /// Solve $A X = B$ for an arbitrary-layout `n × k` right-hand side `rhs` into `out` using
    /// `ws`, performing **strictly zero heap allocations** once `ws` holds at least
    /// [`Self::solve_mat_workspace_bytes`]`(rhs.ncols())` bytes.
    ///
    /// Supports column-major, row-major, and arbitrary strided views for both `rhs` and `out`.
    /// Each column is scaled independently under extreme binary exponents, and `out` is left
    /// completely unmodified if any validation, overflow, or unrepresentable underflow error occurs.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`Error::InvalidInput`] if this factor was invalidated by a failed [`Self::refactor_into`],
    /// - [`Error::DimensionMismatch`] if `rhs.nrows() != self.len()`, `out.nrows() != self.len()`,
    ///   or `out.ncols() != rhs.ncols()`,
    /// - [`Error::NonFiniteInput`] if `rhs` contains `NaN` or infinite values,
    /// - [`Error::AllocationFailed`] if `ws` must grow and allocation fails, or
    /// - [`Error::NumericalInstability`] if input scaling, intermediate arithmetic, or solution
    ///   restoration overflows or loses a nonzero solution component.
    pub fn solve_mat_into(
        &self,
        rhs: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        self.ensure_valid()?;
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky::solve_mat_into right-hand side row count".to_owned(),
                expected: n,
                actual: rhs.nrows(),
            });
        }
        if out.nrows() != n {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky::solve_mat_into output row count".to_owned(),
                expected: n,
                actual: out.nrows(),
            });
        }
        if out.ncols() != nrhs {
            return Err(Error::DimensionMismatch {
                context: "SparseCholesky::solve_mat_into output column count".to_owned(),
                expected: nrhs,
                actual: out.ncols(),
            });
        }
        if nrhs == 0 || n == 0 {
            return Ok(());
        }

        let wide_rhs = if let Some(packed) = rhs
            .try_as_col_major_slice()
            .or_else(|| rhs.try_as_row_major_slice())
        {
            let wide = with_fma(
                #[inline(always)]
                || needs_scaling(packed),
            );
            if wide {
                validate_finite_mat_named("rhs", rhs)?;
            }
            wide
        } else {
            validate_finite_mat_named("rhs", rhs)?;
            let mut any_wide = false;
            for c in 0..nrhs {
                for r in 0..n {
                    let v = rhs[(r, c)];
                    let exponent = (v.abs().to_bits() >> 52) as u32;
                    if v != 0.0 && exponent.wrapping_sub(623) > 800 {
                        any_wide = true;
                        break;
                    }
                }
                if any_wide {
                    break;
                }
            }
            any_wide
        };

        let req = self.solve_mat_workspace_bytes(nrhs)?;
        let frame = ws.try_scope(req)?;
        let (w_all, frame) = frame.try_alloc::<f64>(n * nrhs)?;
        let (retry_buf, frame) = frame.try_alloc::<f64>(2 * n)?;
        let (col_shifts, frame) = frame.try_alloc::<u32>(nrhs)?;
        let (col_nonzero, _) = frame.try_alloc::<u32>(nrhs)?;

        let use_scaling = self.scaled || wide_rhs;
        if use_scaling || self.fused {
            for c in 0..nrhs {
                let nz = col_has_nonzero(rhs, c);
                col_nonzero[c] = u32::from(nz);
                col_shifts[c] = if nz && use_scaling {
                    common_shift((0..n).map(|i| (rhs[(i, c)], self.exp_at(i))))? as u32
                } else {
                    0
                };
            }
        }

        // Solve strips into `w_all` and restore equilibration in scratch before touching `out`.
        with_fma(
            #[inline(always)]
            || -> Result<()> {
                let mut col_off = 0_usize;
                while nrhs - col_off >= 16 {
                    let strip_slice = &mut w_all[col_off * n..(col_off + 16) * n];
                    self.solve_rhs_strip::<16>(
                        rhs,
                        col_off,
                        strip_slice,
                        retry_buf,
                        use_scaling,
                        &col_shifts[col_off..col_off + 16],
                        &col_nonzero[col_off..col_off + 16],
                    )?;
                    col_off += 16;
                }
                if nrhs - col_off >= 8 {
                    let strip_slice = &mut w_all[col_off * n..(col_off + 8) * n];
                    self.solve_rhs_strip::<8>(
                        rhs,
                        col_off,
                        strip_slice,
                        retry_buf,
                        use_scaling,
                        &col_shifts[col_off..col_off + 8],
                        &col_nonzero[col_off..col_off + 8],
                    )?;
                    col_off += 8;
                }
                if nrhs - col_off >= 4 {
                    let strip_slice = &mut w_all[col_off * n..(col_off + 4) * n];
                    self.solve_rhs_strip::<4>(
                        rhs,
                        col_off,
                        strip_slice,
                        retry_buf,
                        use_scaling,
                        &col_shifts[col_off..col_off + 4],
                        &col_nonzero[col_off..col_off + 4],
                    )?;
                    col_off += 4;
                }
                if nrhs - col_off >= 2 {
                    let strip_slice = &mut w_all[col_off * n..(col_off + 2) * n];
                    self.solve_rhs_strip::<2>(
                        rhs,
                        col_off,
                        strip_slice,
                        retry_buf,
                        use_scaling,
                        &col_shifts[col_off..col_off + 2],
                        &col_nonzero[col_off..col_off + 2],
                    )?;
                    col_off += 2;
                }
                if nrhs - col_off == 1 {
                    let strip_slice = &mut w_all[col_off * n..(col_off + 1) * n];
                    self.solve_rhs_strip::<1>(
                        rhs,
                        col_off,
                        strip_slice,
                        retry_buf,
                        use_scaling,
                        &col_shifts[col_off..col_off + 1],
                        &col_nonzero[col_off..col_off + 1],
                    )?;
                }

                // All strips succeeded and passed restoration checks; commit unpermuted results to `out`.
                let mut commit_off = 0_usize;
                while nrhs - commit_off >= 16 {
                    let strip_slice = &w_all[commit_off * n..(commit_off + 16) * n];
                    self.commit_rhs_strip::<16>(strip_slice, &mut out, commit_off);
                    commit_off += 16;
                }
                if nrhs - commit_off >= 8 {
                    let strip_slice = &w_all[commit_off * n..(commit_off + 8) * n];
                    self.commit_rhs_strip::<8>(strip_slice, &mut out, commit_off);
                    commit_off += 8;
                }
                if nrhs - commit_off >= 4 {
                    let strip_slice = &w_all[commit_off * n..(commit_off + 4) * n];
                    self.commit_rhs_strip::<4>(strip_slice, &mut out, commit_off);
                    commit_off += 4;
                }
                if nrhs - commit_off >= 2 {
                    let strip_slice = &w_all[commit_off * n..(commit_off + 2) * n];
                    self.commit_rhs_strip::<2>(strip_slice, &mut out, commit_off);
                    commit_off += 2;
                }
                if nrhs - commit_off == 1 {
                    let strip_slice = &w_all[commit_off * n..(commit_off + 1) * n];
                    self.commit_rhs_strip::<1>(strip_slice, &mut out, commit_off);
                }
                Ok(())
            },
        )
    }

    #[inline(always)]
    #[allow(
        clippy::too_many_arguments,
        reason = "internal strip solver passes pre-checked workspace slices without heap wrappers"
    )]
    fn solve_rhs_strip<const R: usize>(
        &self,
        rhs: MatRef<'_, f64>,
        col_off: usize,
        strip_flat: &mut [f64],
        retry_buf: &mut [f64],
        use_scaling: bool,
        shifts_u32: &[u32],
        nonzero_u32: &[u32],
    ) -> Result<()> {
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        let w = strip_flat.as_chunks_mut::<R>().0;

        self.load_permuted_strip::<R>(rhs, col_off, w, use_scaling, shifts_u32);

        if self.fused || use_scaling {
            self.substitute_strip_in_place::<R, true>(w)?;
            let scales = col_magnitude_scales(w);
            for r in 0..R {
                if nonzero_u32[r] == 0 {
                    for row in w.iter_mut() {
                        row[r] = 0.0;
                    }
                    continue;
                }
                if !scales[r].is_finite() {
                    return Err(Error::NumericalInstability {
                        detail: "SparseCholesky::solve_mat_into triangular solve produced non-finite value".to_owned(),
                    });
                }
                if scales[r] == 0.0 {
                    return Err(Error::NumericalInstability {
                        detail:
                            "SparseCholesky::solve_mat_into solution underflowed completely to zero"
                                .to_owned(),
                    });
                }
                if use_scaling {
                    let shift = shifts_u32[r] as i32;
                    for (slot_row, &orig) in w.iter_mut().zip(&sym.perm) {
                        slot_row[r] = checked_solution(slot_row[r], self.exp_at(orig) - shift)?;
                    }
                }
            }
        } else {
            self.substitute_strip_in_place::<R, false>(w)?;
            let scales = col_magnitude_scales(w);
            for r in 0..R {
                if !scales[r].is_finite() || scales[r] == 0.0 {
                    if scales[r] == 0.0 && !col_has_nonzero(rhs, col_off + r) {
                        continue;
                    }
                    // Retry single column `col_off + r` with FUSED=true for cancelling overflow.
                    let (b_col, w_col) = retry_buf.split_at_mut(n);
                    for i in 0..n {
                        b_col[i] = rhs[(i, col_off + r)];
                    }
                    let retry_scale = self.substitute::<true>(b_col, w_col, 0)?;
                    if !retry_scale.is_finite() || retry_scale == 0.0 {
                        return Err(Error::NumericalInstability {
                            detail: "SparseCholesky::solve_mat_into triangular solve overflowed or underflowed".to_owned(),
                        });
                    }
                    for i in 0..n {
                        w[i][r] = w_col[i];
                    }
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn load_permuted_strip<const R: usize>(
        &self,
        rhs: MatRef<'_, f64>,
        col_off: usize,
        w: &mut [[f64; R]],
        use_scaling: bool,
        shifts_u32: &[u32],
    ) {
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        if !use_scaling {
            if let Some((data, cs)) = rhs.try_strided_col_major() {
                let cols: [&[f64]; R] =
                    std::array::from_fn(|r| &data[(col_off + r) * cs..(col_off + r) * cs + n]);
                for (dst, &orig) in w.iter_mut().zip(&sym.perm) {
                    *dst = std::array::from_fn(|r| cols[r][orig]);
                }
                return;
            }
            if let Some((data, rs)) = rhs.try_strided_row_major() {
                for (dst, &orig) in w.iter_mut().zip(&sym.perm) {
                    let base = orig * rs + col_off;
                    dst.copy_from_slice(&data[base..base + R]);
                }
                return;
            }
            for (dst, &orig) in w.iter_mut().zip(&sym.perm) {
                *dst = std::array::from_fn(|r| rhs[(orig, col_off + r)]);
            }
        } else {
            let shifts: [i32; R] = std::array::from_fn(|r| shifts_u32[r] as i32);
            for (dst, &orig) in w.iter_mut().zip(&sym.perm) {
                let e = self.exp_at(orig);
                *dst = std::array::from_fn(|r| {
                    scale_by_pow2_exp(rhs[(orig, col_off + r)], e + shifts[r])
                });
            }
        }
    }

    #[inline(always)]
    fn substitute_strip_in_place<const R: usize, const FUSED: bool>(
        &self,
        w: &mut [[f64; R]],
    ) -> Result<()> {
        let sym = &*self.symbolic.inner;
        if FUSED {
            for j in 0..sym.n {
                self.panel::<1>(j, sym.l_col_ptr[j + 1])
                    .forward_rhs::<R, true>(w, j)?;
            }
            for j in (0..sym.n).rev() {
                self.panel::<1>(j, sym.l_col_ptr[j + 1])
                    .backward_rhs::<R, true>(w, j)?;
            }
        } else {
            for bounds in sym.panels.windows(2) {
                let j = bounds[0];
                let end = sym.l_col_ptr[j + 1];
                match bounds[1] - j {
                    4 => self.panel::<4>(j, end).forward_rhs::<R, false>(w, j)?,
                    3 => self.panel::<3>(j, end).forward_rhs::<R, false>(w, j)?,
                    2 => self.panel::<2>(j, end).forward_rhs::<R, false>(w, j)?,
                    _ => self.panel::<1>(j, end).forward_rhs::<R, false>(w, j)?,
                }
            }
            for bounds in sym.panels.windows(2).rev() {
                let j = bounds[0];
                let end = sym.l_col_ptr[j + 1];
                match bounds[1] - j {
                    4 => self.panel::<4>(j, end).backward_rhs::<R, false>(w, j)?,
                    3 => self.panel::<3>(j, end).backward_rhs::<R, false>(w, j)?,
                    2 => self.panel::<2>(j, end).backward_rhs::<R, false>(w, j)?,
                    _ => self.panel::<1>(j, end).backward_rhs::<R, false>(w, j)?,
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn commit_rhs_strip<const R: usize>(
        &self,
        strip_flat: &[f64],
        out: &mut MatMut<'_, f64>,
        col_off: usize,
    ) {
        let sym = &*self.symbolic.inner;
        let n = sym.n;
        let w = strip_flat.as_chunks::<R>().0;

        if out.col_stride() == 1 {
            for (orig, &k) in sym.inv_perm.iter().enumerate() {
                if let Some(row_dst) = out.row_slice_mut(orig, col_off, R) {
                    row_dst.copy_from_slice(&w[k]);
                }
            }
            return;
        }
        if out.row_stride() == 1 {
            for (r, ()) in [(); R].into_iter().enumerate() {
                if let Some(col_dst) = out.col_slice_mut(0, col_off + r, n) {
                    for (slot, &k) in col_dst.iter_mut().zip(&sym.inv_perm) {
                        *slot = w[k][r];
                    }
                }
            }
            return;
        }
        for (orig, &k) in sym.inv_perm.iter().enumerate() {
            for (r, &val) in w[k].iter().enumerate() {
                out[(orig, col_off + r)] = val;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cholesky::SparseCholesky;
    use crate::csc::CscMat;
    use linearspan_core::{Error, Mat, MatMut, MatRef, Workspace, l2_norm};

    fn build_grid_3d(side: usize) -> CscMat {
        let n = side * side * side;
        let mut triplets = Vec::with_capacity(7 * n);
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let u = (z * side + y) * side + x;
                    triplets.push((u, u, 6.1 + 0.01 * ((u % 9) as f64)));
                    if x + 1 < side {
                        let v = u + 1;
                        triplets.push((v, u, -1.0));
                    }
                    if y + 1 < side {
                        let v = u + side;
                        triplets.push((v, u, -0.97));
                    }
                    if z + 1 < side {
                        let v = u + side * side;
                        triplets.push((v, u, -0.94));
                    }
                }
            }
        }
        CscMat::from_triplets(n, n, &triplets).unwrap()
    }

    #[test]
    fn solve_mat_matches_single_rhs_across_odd_widths_and_strided_layouts() {
        let a = build_grid_3d(6); // N = 216, exercises width-1..4 supernode panels & contiguous tails
        let n = a.nrows();
        let chol = SparseCholesky::factor(&a).unwrap();
        let mut ws = Workspace::new();

        for nrhs in [0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33] {
            let rhs_cm = Mat::from_fn(n, nrhs, |i, j| {
                if j == 3 {
                    0.0
                } else {
                    ((i * 7 + j * 13) as f64 * 0.19).sin() - 0.35 * ((i + 3 * j) as f64).cos()
                }
            });
            let sol_owned = chol.solve_mat(rhs_cm.as_ref()).unwrap();
            assert_eq!(sol_owned.shape(), (n, nrhs));

            // Row-major RHS -> strided padded output
            let rhs_rm = Mat::from_fn_row_major(n, nrhs, |i, j| rhs_cm[(i, j)]);
            let out_rs = nrhs + 3;
            let mut raw_out = vec![77.0_f64; n * out_rs + 5];
            {
                let out_view =
                    MatMut::from_strided_slice_mut(&mut raw_out[2..], n, nrhs, out_rs, 1).unwrap();
                chol.solve_mat_into(rhs_rm.as_ref(), out_view, &mut ws)
                    .unwrap();
            }
            assert_eq!(raw_out[0], 77.0);
            assert_eq!(raw_out[1], 77.0);

            for c in 0..nrhs {
                let b_col: Vec<f64> = (0..n).map(|i| rhs_cm[(i, c)]).collect();
                let x_ref = chol.solve(&b_col).unwrap();
                let got_cm: Vec<f64> = (0..n).map(|i| sol_owned[(i, c)]).collect();
                let got_strided: Vec<f64> = (0..n).map(|i| raw_out[2 + i * out_rs + c]).collect();

                let denom = l2_norm(&x_ref).max(1.0);
                let diff_cm: Vec<f64> = got_cm.iter().zip(&x_ref).map(|(a, b)| a - b).collect();
                let diff_st: Vec<f64> =
                    got_strided.iter().zip(&x_ref).map(|(a, b)| a - b).collect();
                assert!(l2_norm(&diff_cm) / denom <= 1e-14);
                assert!(l2_norm(&diff_st) / denom <= 1e-14);
            }
            for i in 0..n {
                for pad in nrhs..out_rs {
                    assert_eq!(raw_out[2 + i * out_rs + pad], 77.0);
                }
            }
        }
    }

    #[test]
    fn solve_mat_handles_independent_column_scales_and_fails_closed_atomically() {
        // Mixed-scale matrix paired with simultaneously tiny (1e-300), zero, unit, and huge (1e300) RHS columns.
        let s0 = 2.0_f64.powi(400);
        let s1 = 2.0_f64.powi(-400);
        let a = CscMat::from_triplets(
            2,
            2,
            &[
                (0, 0, 4.0 * s0 * s0),
                (1, 0, -s0 * s1),
                (1, 1, 4.0 * s1 * s1),
            ],
        )
        .unwrap();
        let chol = SparseCholesky::factor(&a).unwrap();

        // Columns with wildly different scales in the same matrix B:
        let cols = [
            [3.0 * s0 * 1e-150, 3.0 * s1 * 1e-150],
            [0.0, 0.0],
            [3.0 * s0, 3.0 * s1],
            [3.0 * s0 * 1e150, 3.0 * s1 * 1e150],
        ];
        let rhs = Mat::from_fn(2, 4, |i, j| cols[j][i]);
        let sol = chol.solve_mat(rhs.as_ref()).unwrap();
        for (j, scale) in [1e-150, 0.0, 1.0, 1e150].into_iter().enumerate() {
            assert!((sol[(0, j)] - scale / s0).abs() <= 1e-13 * (scale / s0).abs().max(1e-300));
            assert!((sol[(1, j)] - scale / s1).abs() <= 1e-13 * (scale / s1).abs().max(1e-300));
        }

        // Verify atomic fail-closed protection when a trailing column (col 18) overflows or has NaN!
        let unit_a = CscMat::from_triplets(2, 2, &[(0, 0, 2e-300), (1, 1, 2e-300)]).unwrap();
        let chol_tiny = SparseCholesky::factor(&unit_a).unwrap();
        let mut ws = Workspace::new();
        let mut out_buf = [42.0_f64; 38];

        // Column 18 (second strip after 0..16!) overflows (1e300 / 2e-300 -> Inf):
        let rhs_over = Mat::from_fn(2, 19, |_i, j| if j == 18 { 1e300 } else { 2e-300 });
        {
            let out_mut = MatMut::from_col_major_slice_mut(&mut out_buf, 2, 19).unwrap();
            assert!(matches!(
                chol_tiny.solve_mat_into(rhs_over.as_ref(), out_mut, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
        }
        assert_eq!(out_buf, [42.0_f64; 38]);

        // Non-finite entry in RHS:
        let mut bad_rhs = [1.0_f64; 6];
        bad_rhs[5] = f64::NAN;
        let bad_ref = MatRef::from_col_major_slice(&bad_rhs, 2, 3).unwrap();
        {
            let out_mut = MatMut::from_col_major_slice_mut(&mut out_buf[..6], 2, 3).unwrap();
            assert!(matches!(
                chol.solve_mat_into(bad_ref, out_mut, &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
        }
        assert_eq!(&out_buf[..6], &[42.0_f64; 6]);

        // Component subnormal division underflow ([f64::MAX, f64::from_bits(1)] on 4*I)
        // must fail closed atomically without flushing the tiny component to zero.
        let diag4 = CscMat::from_triplets(2, 2, &[(0, 0, 4.0), (1, 1, 4.0)]).unwrap();
        let chol4 = SparseCholesky::factor(&diag4).unwrap();
        for big in [1.0, f64::MAX] {
            let sub_rhs = Mat::from_fn(2, 2, |i, j| {
                if j == 0 {
                    4.0
                } else if i == 0 {
                    big
                } else {
                    f64::from_bits(1)
                }
            });
            let out_mut = MatMut::from_col_major_slice_mut(&mut out_buf[..4], 2, 2).unwrap();
            assert!(matches!(
                chol4.solve_mat_into(sub_rhs.as_ref(), out_mut, &mut ws),
                Err(Error::NumericalInstability { .. })
            ));
            assert_eq!(&out_buf[..4], &[42.0_f64; 4]);
        }
    }
}
