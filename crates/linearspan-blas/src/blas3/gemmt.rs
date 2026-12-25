//! Native BLIS Level-3 BLAS triangular-output matrix-matrix multiplication (`gemmt_lower_*` and
//! `gemmt_upper_*`):
//!
//! - Lower-triangular update: $C_{ij} \leftarrow \beta C_{ij} + \alpha (A B)_{ij}$ for $i \ge j$
//!   ([`gemmt_lower_into`], [`gemmt_lower_into_with_frame`]).
//! - Upper-triangular update: $C_{ij} \leftarrow \beta C_{ij} + \alpha (A B)_{ij}$ for $i \le j$
//!   ([`gemmt_upper_into`], [`gemmt_upper_into_with_frame`]).
//!
//! Evaluates the triangular skip predicate directly inside the cache-blocked BLIS `(jc, pc, ic)`
//! macro-kernel across AVX2 (`8 × 6`), NEON (`8 × 4`), and the pure-safe `4 × 4` `f64::mul_add`
//! scalar reference, packing each `MC × KC` `A` panel at most once, skipping strictly-opposite
//! panels and micro-tiles completely (~50% fewer FLOPs than full `gemm`), isolating the unread
//! opposite strict triangle from `NaN`/`±Inf` bit patterns, ignoring old `C` entries when
//! `beta == 0.0`, preserving `0`-ULP `1T == NT` determinism, and performing strictly `0` heap
//! allocations with a warmed [`Workspace`] or pre-sized [`WorkspaceFrame`].

#[cfg(feature = "rayon")]
use std::sync::Mutex;

use linearspan_core::{
    Error, Execution, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame,
    exact::sum_triple_products, validate_finite_slice_named, validate_square_mat,
};
#[cfg(feature = "rayon")]
use linearspan_core::{auto_gemm_par, execute_chunks, in_outer_rayon_worker};

use crate::products::{ordinary, ordinary_matrix};
use crate::simd::PRODUCT_DEPTH;

use super::check_factor_size;

/// Row/column cache-blocking dimensions for the pure-safe `4 × 4` `f64::mul_add` scalar reference
/// triangular BLIS macro-kernel (compact under Miri to exercise multi-panel blocking).
#[cfg(not(miri))]
const SCALAR_MC: usize = 64;
#[cfg(miri)]
const SCALAR_MC: usize = 16;

#[cfg(not(miri))]
const SCALAR_NC: usize = 64;
#[cfg(miri)]
const SCALAR_NC: usize = 16;

#[cfg(feature = "rayon")]
const MAX_SCALAR_SLABS: usize = if cfg!(miri) { 4 } else { 32 };
#[cfg(feature = "rayon")]
const MIN_SCALAR_SLAB_WIDTH: usize = 4;

#[inline]
const fn round_up_4(n: usize) -> usize {
    n.div_ceil(4) * 4
}

/// Elements of `f64` scratch required by a single sequential scalar BLIS slab of order `n` and
/// reduction depth `k` (monotone non-decreasing in `n` and `k`).
#[inline]
const fn scalar_gemmt_slab_elems(n: usize, k: usize) -> usize {
    if n == 0 || k == 0 {
        return 0;
    }
    let mc = if n < SCALAR_MC { n } else { SCALAR_MC };
    let nc = if n < SCALAR_NC { n } else { SCALAR_NC };
    let kc = if k < PRODUCT_DEPTH { k } else { PRODUCT_DEPTH };
    (round_up_4(mc) * kc + round_up_4(nc) * kc).next_multiple_of(8)
}

/// Monotone parallel slab count for the pure-safe scalar `4 × 4` triangular macro-kernel.
#[inline]
fn resolve_scalar_gemmt_slabs(n: usize, k: usize, par: Par, split_dim: usize) -> usize {
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (n, k, par, split_dim);
        1
    }
    #[cfg(feature = "rayon")]
    {
        if split_dim < 2 * MIN_SCALAR_SLAB_WIDTH
            || matches!(par, Par::Seq | Par::Threads(0 | 1))
            || in_outer_rayon_worker()
        {
            return 1;
        }
        let min_work: u128 = if cfg!(miri) { 1 } else { 320_000 };
        let work_fmas = ((n as u128).saturating_mul((n as u128).saturating_add(1)) / 2)
            .saturating_mul(k as u128);
        let max_by_work = (work_fmas / min_work).min(MAX_SCALAR_SLABS as u128) as usize;
        if max_by_work <= 1 || (par == Par::Auto && auto_gemm_par(n, k, n) == Par::Seq) {
            return 1;
        }
        let desired = par.partition_budget().min(MAX_SCALAR_SLABS);
        let max_useful = split_dim / MIN_SCALAR_SLAB_WIDTH;
        desired.min(max_useful).min(max_by_work).max(1)
    }
}

#[inline]
fn gemmt_workspace_bytes_par(n: usize, k: usize, par: Par) -> Result<usize> {
    if n == 0 || k == 0 {
        return Ok(0);
    }
    let scalar = scalar_gemmt_slab_elems(n, k) * resolve_scalar_gemmt_slabs(n, k, par, n);
    let simd = crate::simd::simd_scratch_elems(n, n, k, par, true);
    Workspace::bytes_for::<f64>(scalar.max(simd))
}

/// Sufficient 64-byte aligned scratch capacity in bytes for [`gemmt_lower_into_with_frame`] and
/// [`gemmt_upper_into_with_frame`] on an `n × n` destination and reduction depth `k` (`a` of shape
/// `n × k`, `b` of shape `k × n`) under execution policy `par`.
///
/// Covers both lower and upper output triangles, arbitrary operand/output layouts, scalar and SIMD
/// backends, and all smaller orders `n' <= n` and depths `k' <= k` in the same execution context.
///
/// # Errors
///
/// Returns [`Error::AllocationFailed`] if the byte budget overflows `isize::MAX`.
pub fn gemmt_workspace_bytes<'exec>(
    n: usize,
    k: usize,
    par: impl Into<Execution<'exec>>,
) -> Result<usize> {
    par.into().run(|par| gemmt_workspace_bytes_par(n, k, par))
}

/// Scan only the upper triangle (`0 <= i <= j < n`) of `a`, reporting canonical column-major
/// indices `j * n + i` on any non-finite entry without touching the strict lower triangle (`i > j`).
fn ordinary_upper_matrix(name: &str, a: MatRef<'_, f64>) -> Result<bool> {
    if a.is_empty() || crate::simd::scan_fast_path::<true>(a.transpose(), true) {
        return Ok(true);
    }
    let n = a.nrows();
    let mut normal = true;
    for j in 0..n {
        for i in 0..=j {
            let x = a[(i, j)];
            if !x.is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * n + i,
                });
            }
            normal &= ordinary(x);
        }
    }
    Ok(normal)
}

/// Zero or scale only the active triangle of `c`, leaving the strict opposite triangle untouched.
fn scale_or_zero_triangle<const LOWER: bool>(mut c: MatMut<'_, f64>, beta: f64) {
    let n = c.nrows();
    if n == 0 {
        return;
    }
    if beta == 0.0 {
        for j in 0..n {
            let (r0, len) = if LOWER { (j, n - j) } else { (0, j + 1) };
            if let Some(col_s) = c.col_slice_mut(r0, j, len) {
                col_s.fill(0.0);
            } else {
                for i in r0..r0 + len {
                    c[(i, j)] = 0.0;
                }
            }
        }
    } else if beta != 1.0 {
        for j in 0..n {
            let (r0, len) = if LOWER { (j, n - j) } else { (0, j + 1) };
            if let Some(col_s) = c.col_slice_mut(r0, j, len) {
                crate::simd::scal_dispatch(beta, col_s);
            } else {
                for i in r0..r0 + len {
                    c[(i, j)] *= beta;
                }
            }
        }
    }
}

/// Two-pass exact triple-product fallback on the active triangle only (`LOWER = true`: `i >= j`;
/// `LOWER = false`: `i <= j`). Detects overflow or nonzero underflow on pass 1 before any write.
#[cold]
fn exact_gemmt<const LOWER: bool>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<()> {
    let n = c.nrows();
    let k = if alpha == 0.0 { 0 } else { a.ncols() };
    for commit in [false, true] {
        for j in 0..n {
            let range = if LOWER { j..n } else { 0..j + 1 };
            for i in range {
                if k == 0 && beta != 0.0 && c[(i, j)] == 0.0 {
                    if commit {
                        c[(i, j)] *= beta;
                    }
                    continue;
                }
                let old = (beta != 0.0).then(|| [beta, c[(i, j)], 1.0]);
                let terms = (0..k).map(|p| [alpha, a[(i, p)], b[(p, j)]]);
                let value = sum_triple_products(terms.chain(old))?;
                if commit {
                    c[(i, j)] = value;
                }
            }
        }
    }
    Ok(())
}

/// Pack `a[r0..r0 + mr, k0..k0 + kc]` into contiguous 4-lane interleaved strips for the pure-safe
/// `4 × 4` scalar BLIS reference macro-kernel.
fn pack_rows_4(a: MatRef<'_, f64>, r0: usize, mr: usize, k0: usize, kc: usize, dst: &mut [f64]) {
    let mut r = 0_usize;
    let mut off = 0_usize;
    while r + 4 <= mr {
        let g0 = r0 + r;
        let strip = &mut dst[off..off + 4 * kc];
        for (p, chunk) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            chunk[0] = a[(g0, kp)];
            chunk[1] = a[(g0 + 1, kp)];
            chunk[2] = a[(g0 + 2, kp)];
            chunk[3] = a[(g0 + 3, kp)];
        }
        r += 4;
        off += 4 * kc;
    }
    if r < mr {
        let rem = mr - r;
        let strip = &mut dst[off..off + 4 * kc];
        for (p, chunk) in strip.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let kp = k0 + p;
            chunk[0] = a[(r0 + r, kp)];
            chunk[1] = if rem > 1 { a[(r0 + r + 1, kp)] } else { 0.0 };
            chunk[2] = if rem > 2 { a[(r0 + r + 2, kp)] } else { 0.0 };
            chunk[3] = 0.0;
        }
    }
}

/// Pure-safe `4 × 4` `f64::mul_add` register-tiled microkernel over packed `4 * kc` strips.
#[inline(always)]
fn microkernel_4x4(pa: &[f64], pb: &[f64]) -> [[f64; 4]; 4] {
    let (mut c00, mut c01, mut c02, mut c03) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut c10, mut c11, mut c12, mut c13) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut c20, mut c21, mut c22, mut c23) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut c30, mut c31, mut c32, mut c33) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    let (ca, _) = pa.as_chunks::<4>();
    let (cb, _) = pb.as_chunks::<4>();
    for (av, bv) in ca.iter().zip(cb.iter()) {
        let (a0, a1, a2, a3) = (av[0], av[1], av[2], av[3]);
        let (b0, b1, b2, b3) = (bv[0], bv[1], bv[2], bv[3]);
        c00 = a0.mul_add(b0, c00);
        c01 = a0.mul_add(b1, c01);
        c02 = a0.mul_add(b2, c02);
        c03 = a0.mul_add(b3, c03);
        c10 = a1.mul_add(b0, c10);
        c11 = a1.mul_add(b1, c11);
        c12 = a1.mul_add(b2, c12);
        c13 = a1.mul_add(b3, c13);
        c20 = a2.mul_add(b0, c20);
        c21 = a2.mul_add(b1, c21);
        c22 = a2.mul_add(b2, c22);
        c23 = a2.mul_add(b3, c23);
        c30 = a3.mul_add(b0, c30);
        c31 = a3.mul_add(b1, c31);
        c32 = a3.mul_add(b2, c32);
        c33 = a3.mul_add(b3, c33);
    }
    [
        [c00, c01, c02, c03],
        [c10, c11, c12, c13],
        [c20, c21, c22, c23],
        [c30, c31, c32, c33],
    ]
}

#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Internal scalar microkernel epilogue keeps tile bounds and scalars unboxed."
)]
fn commit_scalar_4x4<const LOWER: bool>(
    c: &mut MatMut<'_, f64>,
    i_base: usize,
    j_base: usize,
    row_off: usize,
    col_off: usize,
    mr_tile: usize,
    nr_tile: usize,
    acc: &[[f64; 4]; 4],
    alpha: f64,
    beta: f64,
    first_k: bool,
) {
    let gi0 = row_off + i_base;
    let gj0 = col_off + j_base;
    for dj in 0..nr_tile {
        let gj = gj0 + dj;
        let (r0, r1) = if LOWER {
            (gj.saturating_sub(gi0), mr_tile)
        } else if gj < gi0 {
            continue;
        } else {
            (0, (gj - gi0 + 1).min(mr_tile))
        };
        for (di, acc_row) in acc.iter().enumerate().take(r1).skip(r0) {
            let slot = &mut c[(i_base + di, j_base + dj)];
            let val = acc_row[dj];
            if first_k && beta == 0.0 {
                *slot = alpha * val;
            } else if first_k && beta != 1.0 {
                *slot = alpha.mul_add(val, beta * *slot);
            } else {
                *slot = alpha.mul_add(val, *slot);
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal scalar BLIS triangular slab kernel keeps hot parameters unboxed."
)]
fn gemmt_slab_scalar_seq<const LOWER: bool>(
    beta: f64,
    mut c_slab: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &mut [f64],
) {
    let (m, n, k) = (c_slab.nrows(), c_slab.ncols(), a.ncols());
    if m == 0 || n == 0 || k == 0 || alpha == 0.0 {
        return;
    }

    let max_mc = m.min(SCALAR_MC);
    let max_nc = n.min(SCALAR_NC);
    let max_kc = k.min(PRODUCT_DEPTH);
    let pa_cap = round_up_4(max_mc) * max_kc;
    let pb_cap = round_up_4(max_nc) * max_kc;
    let (pack_a, rest) = scratch.split_at_mut(pa_cap);
    let pack_b = &mut rest[..pb_cap];
    let b_t = b.transpose();

    let mut j0 = 0_usize;
    while j0 < n {
        let nc = (n - j0).min(max_nc);
        let gj_jc_min = col_off + j0;
        if LOWER && row_off + m <= gj_jc_min {
            break;
        }
        if !LOWER && row_off >= gj_jc_min + nc {
            j0 += nc;
            continue;
        }

        let mut p0 = 0_usize;
        while p0 < k {
            let kc = (k - p0).min(PRODUCT_DEPTH);
            let first_k = p0 == 0;
            pack_rows_4(b_t, gj_jc_min, nc, p0, kc, pack_b);

            let mut i0 = 0_usize;
            while i0 < m {
                let mc = (m - i0).min(max_mc);
                let gi_ic_min = row_off + i0;
                if LOWER && gi_ic_min + mc <= gj_jc_min {
                    i0 += mc;
                    continue;
                }
                if !LOWER && gi_ic_min >= gj_jc_min + nc {
                    break;
                }
                pack_rows_4(a, gi_ic_min, mc, p0, kc, pack_a);

                let jr_start = if LOWER {
                    0
                } else {
                    (gi_ic_min.saturating_sub(gj_jc_min) / 4) * 4
                };
                for jr in (jr_start..nc).step_by(4) {
                    let gj_jr_min = gj_jc_min + jr;
                    if LOWER && gi_ic_min + mc <= gj_jr_min {
                        break;
                    }
                    let nr_tile = (nc - jr).min(4);
                    let pb = &pack_b[jr * kc..jr * kc + 4 * kc];
                    let ir_start = if LOWER {
                        (gj_jr_min.saturating_sub(gi_ic_min) / 4) * 4
                    } else {
                        0
                    };
                    let ir_end = if LOWER {
                        mc
                    } else {
                        mc.min((gj_jr_min + nr_tile).saturating_sub(gi_ic_min))
                    };
                    for ir in (ir_start..ir_end).step_by(4) {
                        let mr_tile = (mc - ir).min(4);
                        let pa = &pack_a[ir * kc..ir * kc + 4 * kc];
                        let acc = microkernel_4x4(pa, pb);
                        commit_scalar_4x4::<LOWER>(
                            &mut c_slab,
                            i0 + ir,
                            j0 + jr,
                            row_off,
                            col_off,
                            mr_tile,
                            nr_tile,
                            &acc,
                            alpha,
                            beta,
                            first_k,
                        );
                    }
                }
                i0 += mc;
            }
            p0 += kc;
        }
        j0 += nc;
    }
}

#[cfg(feature = "rayon")]
struct ScalarParSlab<'a> {
    mat: MatMut<'a, f64>,
    row_off: usize,
    col_off: usize,
    scratch: &'a mut [f64],
}

#[cfg(feature = "rayon")]
fn scalar_tri_slab_end<const LOWER: bool>(
    dim: usize,
    part: usize,
    parts: usize,
    split_cols: bool,
    start: usize,
) -> usize {
    if part == parts {
        return dim;
    }
    let n = dim as u128;
    let p = parts as u128;
    let from_end = LOWER == split_cols;
    let i = if from_end { parts - part } else { part } as u128;
    let twice = n * (n + 1);
    let count = ((twice / p) * i + (twice % p) * i / p).isqrt() as usize;
    let target = if from_end { dim - count } else { count };
    let cut = ((target as u128 + 2) / 4) * 4;
    cut.clamp((start + 1) as u128, (dim - (parts - part)) as u128) as usize
}

#[cfg(feature = "rayon")]
fn run_scalar_gemmt_par_slabs<const LOWER: bool>(
    out: MatMut<'_, f64>,
    par: Par,
    num_slabs: usize,
    per_slab: usize,
    frame: WorkspaceFrame<'_>,
    kernel: impl Fn(MatMut<'_, f64>, usize, usize, &mut [f64]) + Sync,
) -> Result<()> {
    let split_cols = out.is_col_major();
    let split_dim = if split_cols { out.ncols() } else { out.nrows() };
    let (all_scratch, _) = frame.try_alloc::<f64>(per_slab * num_slabs)?;
    let mut slabs: [Mutex<Option<ScalarParSlab<'_>>>; MAX_SCALAR_SLABS] =
        [const { Mutex::new(None) }; MAX_SCALAR_SLABS];

    let mut mat_rem = out;
    let mut s_rem = all_scratch;
    let mut offset = 0_usize;
    for (idx, slot) in slabs.iter_mut().enumerate().take(num_slabs) {
        let len = scalar_tri_slab_end::<LOWER>(split_dim, idx + 1, num_slabs, split_cols, offset)
            - offset;
        let (mat_part, mat_next) = if split_cols {
            mat_rem.split_at_col_mut(len)?
        } else {
            mat_rem.split_at_row_mut(len)?
        };
        mat_rem = mat_next;
        let (s_part, s_next) = s_rem.split_at_mut(per_slab);
        s_rem = s_next;
        let (row_off, col_off) = if split_cols { (0, offset) } else { (offset, 0) };
        *slot.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(ScalarParSlab {
            mat: mat_part,
            row_off,
            col_off,
            scratch: s_part,
        });
        offset += len;
    }

    execute_chunks(par, num_slabs, 1, |start, end| {
        for slot in &slabs[start..end] {
            let item = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(slab) = item {
                kernel(slab.mat, slab.row_off, slab.col_off, slab.scratch);
            }
        }
    });
    Ok(())
}

fn gemmt_scalar_mode<const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (n, k) = (c.nrows(), a.ncols());
    let per_slab = scalar_gemmt_slab_elems(n, k);

    #[cfg(feature = "rayon")]
    {
        let split_dim = if c.is_col_major() || c.is_row_major() {
            n
        } else {
            0
        };
        let num_slabs = resolve_scalar_gemmt_slabs(n, k, par, split_dim);
        if num_slabs > 1 {
            return run_scalar_gemmt_par_slabs::<LOWER>(
                c,
                par,
                num_slabs,
                per_slab,
                frame,
                |c_part, r_off, c_off, s| {
                    gemmt_slab_scalar_seq::<LOWER>(beta, c_part, alpha, a, b, r_off, c_off, s);
                },
            );
        }
    }

    #[cfg(not(feature = "rayon"))]
    let _ = par;

    let (scratch, _) = frame.try_alloc::<f64>(per_slab)?;
    gemmt_slab_scalar_seq::<LOWER>(beta, c, alpha, a, b, 0, 0, scratch);
    Ok(())
}

/// Pure-safe `4 × 4` `f64::mul_add` BLIS scalar reference `gemmt` on validated ordinary inputs.
fn gemmt_scalar_into_with_frame<const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let (n, k) = (c.nrows(), a.ncols());
    if n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0 {
        scale_or_zero_triangle::<LOWER>(c, beta);
        return Ok(());
    }
    let (c, a, b, lower) = if !c.is_col_major() && c.is_row_major() {
        (c.transpose_mut(), b.transpose(), a.transpose(), !LOWER)
    } else {
        (c, a, b, LOWER)
    };
    if lower {
        gemmt_scalar_mode::<true>(beta, c, alpha, a, b, par, frame)
    } else {
        gemmt_scalar_mode::<false>(beta, c, alpha, a, b, par, frame)
    }
}

fn validate_gemmt_shapes(
    c: MatRef<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<usize> {
    let n = validate_square_mat(c)?;
    if a.nrows() != n {
        return Err(Error::DimensionMismatch {
            context: "gemmt a.nrows vs c.nrows".to_owned(),
            expected: n,
            actual: a.nrows(),
        });
    }
    if b.ncols() != n {
        return Err(Error::DimensionMismatch {
            context: "gemmt b.ncols vs c.ncols".to_owned(),
            expected: n,
            actual: b.ncols(),
        });
    }
    if a.ncols() != b.nrows() {
        return Err(Error::DimensionMismatch {
            context: "gemmt inner dimension (a.ncols vs b.nrows)".to_owned(),
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    check_factor_size(a)?;
    check_factor_size(b)?;
    Ok(n)
}

fn validate_finite_active_triangle<const LOWER: bool>(
    name: &str,
    c: MatRef<'_, f64>,
) -> Result<()> {
    let fast_ok = if LOWER {
        crate::simd::scan_fast_path::<false>(c, true)
    } else {
        crate::simd::scan_fast_path::<false>(c.transpose(), true)
    };
    if fast_ok {
        return Ok(());
    }
    let n = c.nrows();
    for j in 0..n {
        let range = if LOWER { j..n } else { 0..j + 1 };
        for i in range {
            if !c[(i, j)].is_finite() {
                return Err(Error::NonFiniteInput {
                    name: name.to_owned(),
                    index: j * n + i,
                });
            }
        }
    }
    Ok(())
}

fn checked_gemmt_with_frame<const LOWER: bool>(
    beta: f64,
    mut c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    mut frame: WorkspaceFrame<'_>,
) -> Result<()> {
    let n = validate_gemmt_shapes(c.as_ref(), a, b)?;
    validate_finite_slice_named("alpha", &[alpha])?;
    validate_finite_slice_named("beta", &[beta])?;
    if n == 0 {
        return Ok(());
    }

    let k = a.ncols();
    let active = alpha != 0.0 && k != 0;
    if !active && beta == 1.0 {
        return validate_finite_active_triangle::<LOWER>("c", c.as_ref());
    }

    if active
        && ordinary(alpha)
        && (beta == 0.0 || ordinary(beta))
        && !matches!(par, Par::Threads(t) if t > 1)
        && crate::simd::try_gemmt_fused_checked::<LOWER>(beta, &mut c, alpha, a, b, par, &mut frame)
    {
        return Ok(());
    }

    let ord_a = if active {
        ordinary_matrix("a", a, false)?
    } else {
        true
    };
    let ord_b = if active {
        ordinary_matrix("b", b, false)?
    } else {
        true
    };
    let ord_c = if beta != 0.0 {
        if LOWER {
            ordinary_matrix("c", c.as_ref(), true)?
        } else {
            ordinary_upper_matrix("c", c.as_ref())?
        }
    } else {
        true
    };

    if !active {
        if beta == 0.0 || (ordinary(beta) && ord_c) {
            scale_or_zero_triangle::<LOWER>(c, beta);
            return Ok(());
        }
        return exact_gemmt::<LOWER>(beta, c, 0.0, a, b);
    }

    let all_ordinary =
        ordinary(alpha) && ord_a && ord_b && (beta == 0.0 || (ordinary(beta) && ord_c));
    if !all_ordinary {
        return exact_gemmt::<LOWER>(beta, c, alpha, a, b);
    }

    if crate::simd::has_simd_blas3() {
        return crate::simd::gemmt_simd_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame);
    }
    gemmt_scalar_into_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame)
}

fn run_gemmt_exec<'exec, const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    par.into()
        .run(|par| checked_gemmt_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame))
}

/// Compute the lower-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le j \le i < n$
/// using a caller-provided [`WorkspaceFrame`].
///
/// Exploits ~50% FLOP reduction relative to full [`super::gemm_into_with_frame`] via a native
/// BLIS triangular macro-kernel. Entries in the strict upper triangle ($i < j$) of `c`
/// are never read or written (even if populated with `NaN` or `±Inf`), and when `beta == 0.0`
/// pre-existing entries in the lower triangle of `c` are overwritten without reading. Reserve
/// [`gemmt_workspace_bytes`] bytes for `frame` to guarantee strictly `0` heap allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas3::{gemmt_lower_into_with_frame, gemmt_workspace_bytes};
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[f64::NAN, f64::NAN, f64::NAN, f64::NAN], 2, 2)?;
/// let mut ws = Workspace::with_capacity_bytes(gemmt_workspace_bytes(2, 2, Par::Seq)?)?;
/// gemmt_lower_into_with_frame(0.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, ws.scope())?;
/// assert_eq!((c[(0, 0)], c[(1, 0)], c[(1, 1)]), (19.0, 43.0, 50.0));
/// assert!(c[(0, 1)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `c` is not square or `a`/`b` dimensions are
/// incompatible with `c`, [`Error::InvalidInput`] on logical factor size overflow,
/// [`Error::NonFiniteInput`] if `alpha`, `beta`, active `a`/`b` (when `alpha != 0.0 && k > 0`), or
/// the lower triangle of `c` (when `beta != 0.0`) contains `NaN`/`±Inf`,
/// [`Error::AllocationFailed`] if `frame` lacks required packing capacity, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or underflows a
/// mathematically nonzero value to `0.0`. All errors leave `c` untouched.
pub fn gemmt_lower_into_with_frame<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    run_gemmt_exec::<true>(beta, c, alpha, a, b, par, frame)
}

/// Compute the lower-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le j \le i < n$
/// using a reusable [`Workspace`].
///
/// Leaves the strict upper triangle ($i < j$) of `c` unread and bitwise untouched, overwrites the
/// lower triangle without reading when `beta == 0.0`, and performs strictly `0` heap allocations
/// once `ws` has been warmed up or pre-allocated to [`gemmt_workspace_bytes`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::gemmt_lower_into;
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[2.0, 1.0, 0.0, 3.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[1.0, 4.0, 2.0, 5.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[10.0, f64::NAN, 20.0, 30.0], 2, 2)?;
/// let mut ws = Workspace::new();
/// gemmt_lower_into(1.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, &mut ws)?;
/// assert_eq!((c[(0, 0)], c[(1, 0)], c[(1, 1)]), (14.0, 26.0, 45.0));
/// assert!(c[(0, 1)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Checks the same dimension, finiteness, range, and workspace-allocation conditions as
/// [`gemmt_lower_into_with_frame`], leaving `c` untouched on error.
pub fn gemmt_lower_into<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into().run(|par| {
        let n = validate_gemmt_shapes(c.as_ref(), a, b)?;
        let need = if alpha != 0.0 && a.ncols() != 0 {
            gemmt_workspace_bytes_par(n, a.ncols(), par)?
        } else {
            0
        };
        let frame = ws.try_scope(need)?;
        run_gemmt_exec::<true>(beta, c, alpha, a, b, par, frame)
    })
}

/// Compute the upper-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le i \le j < n$
/// using a caller-provided [`WorkspaceFrame`].
///
/// Exploits ~50% FLOP reduction relative to full [`super::gemm_into_with_frame`] via a native
/// BLIS triangular macro-kernel. Entries in the strict lower triangle ($i > j$) of `c`
/// are never read or written (even if populated with `NaN` or `±Inf`), and when `beta == 0.0`
/// pre-existing entries in the upper triangle of `c` are overwritten without reading. Reserve
/// [`gemmt_workspace_bytes`] bytes for `frame` to guarantee strictly `0` heap allocations.
///
/// # Examples
///
/// ```
/// use linearspan_blas::blas3::{gemmt_upper_into_with_frame, gemmt_workspace_bytes};
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[f64::NAN, f64::NAN, f64::NAN, f64::NAN], 2, 2)?;
/// let mut ws = Workspace::with_capacity_bytes(gemmt_workspace_bytes(2, 2, Par::Seq)?)?;
/// gemmt_upper_into_with_frame(0.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, ws.scope())?;
/// assert_eq!((c[(0, 0)], c[(0, 1)], c[(1, 1)]), (19.0, 22.0, 50.0));
/// assert!(c[(1, 0)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `c` is not square or `a`/`b` dimensions are
/// incompatible with `c`, [`Error::InvalidInput`] on logical factor size overflow,
/// [`Error::NonFiniteInput`] if `alpha`, `beta`, active `a`/`b` (when `alpha != 0.0 && k > 0`), or
/// the upper triangle of `c` (when `beta != 0.0`) contains `NaN`/`±Inf`,
/// [`Error::AllocationFailed`] if `frame` lacks required packing capacity, or
/// [`Error::NumericalInstability`] if an exact output entry overflows `f64::MAX` or underflows a
/// mathematically nonzero value to `0.0`. All errors leave `c` untouched.
pub fn gemmt_upper_into_with_frame<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    run_gemmt_exec::<false>(beta, c, alpha, a, b, par, frame)
}

/// Compute the upper-triangular matrix product update
/// $C_{ij} \leftarrow \beta C_{ij} + \alpha \sum_{p=0}^{k-1} A_{ip} B_{pj}$ for $0 \le i \le j < n$
/// using a reusable [`Workspace`].
///
/// Leaves the strict lower triangle ($i > j$) of `c` unread and bitwise untouched, overwrites the
/// upper triangle without reading when `beta == 0.0`, and performs strictly `0` heap allocations
/// once `ws` has been warmed up or pre-allocated to [`gemmt_workspace_bytes`].
///
/// # Examples
///
/// ```
/// use linearspan_blas::gemmt_upper_into;
/// use linearspan_core::{Mat, Par, Workspace};
///
/// let a = Mat::from_row_major_slice(&[2.0, 1.0, 0.0, 3.0], 2, 2)?;
/// let b = Mat::from_row_major_slice(&[1.0, 4.0, 2.0, 5.0], 2, 2)?;
/// let mut c = Mat::from_row_major_slice(&[10.0, 20.0, f64::NAN, 30.0], 2, 2)?;
/// let mut ws = Workspace::new();
/// gemmt_upper_into(1.0, c.as_mut(), 1.0, a.as_ref(), b.as_ref(), Par::Seq, &mut ws)?;
/// assert_eq!((c[(0, 0)], c[(0, 1)], c[(1, 1)]), (14.0, 33.0, 45.0));
/// assert!(c[(1, 0)].is_nan());
/// # Ok::<(), linearspan_core::Error>(())
/// ```
///
/// # Errors
///
/// Checks the same dimension, finiteness, range, and workspace-allocation conditions as
/// [`gemmt_upper_into_with_frame`], leaving `c` untouched on error.
pub fn gemmt_upper_into<'exec>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: impl Into<Execution<'exec>>,
    ws: &mut Workspace,
) -> Result<()> {
    par.into().run(|par| {
        let n = validate_gemmt_shapes(c.as_ref(), a, b)?;
        let need = if alpha != 0.0 && a.ncols() != 0 {
            gemmt_workspace_bytes_par(n, a.ncols(), par)?
        } else {
            0
        };
        let frame = ws.try_scope(need)?;
        run_gemmt_exec::<false>(beta, c, alpha, a, b, par, frame)
    })
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat, MatRef, Par, Workspace};

    use super::{
        gemmt_lower_into, gemmt_lower_into_with_frame, gemmt_upper_into,
        gemmt_upper_into_with_frame, gemmt_workspace_bytes,
    };
    use crate::blas3::gemm_into;

    #[test]
    fn gemmt_lower_and_upper_match_gemm_on_active_triangle_and_isolate_opposite_nan() {
        let mut ws = Workspace::new();
        let sizes: &[(usize, usize)] = if cfg!(miri) {
            &[(0, 0), (1, 1), (7, 5), (8, 9), (9, 7), (21, 19)]
        } else {
            &[
                (0, 0),
                (1, 1),
                (3, 5),
                (15, 17),
                (16, 16),
                (17, 23),
                (33, 29),
                (65, 67),
                (129, 65),
            ]
        };
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x1234);

        for &(n, k) in sizes {
            let a_cm = Mat::from_fn(n, k, |i, p| {
                ((i * 7 + p * 11 + 3) % 29) as f64 * 0.125 - 1.5
            });
            let b_cm = Mat::from_fn(k, n, |p, j| {
                ((p * 5 + j * 13 + 1) % 31) as f64 * 0.125 - 1.75
            });
            let a_rm = a_cm.to_row_major();
            let b_rm = b_cm.to_row_major();

            let c_init = Mat::from_fn(n, n, |i, j| ((i * 3 + j * 5 + 2) % 17) as f64 * 0.25 - 2.0);
            let mut full = c_init.clone();
            gemm_into(
                -0.5,
                full.as_mut(),
                1.25,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            for (a_view, b_view, row_out) in [
                (a_cm.as_ref(), b_cm.as_ref(), false),
                (a_rm.as_ref(), b_cm.as_ref(), true),
                (a_cm.as_ref(), b_rm.as_ref(), false),
            ] {
                let mut c_lo = if row_out {
                    c_init.to_row_major()
                } else {
                    c_init.clone()
                };
                let mut c_up = if row_out {
                    c_init.to_row_major()
                } else {
                    c_init.clone()
                };
                for j in 0..n {
                    for i in 0..j {
                        c_lo[(i, j)] = sentinel;
                    }
                    for i in (j + 1)..n {
                        c_up[(i, j)] = sentinel;
                    }
                }

                gemmt_lower_into(-0.5, c_lo.as_mut(), 1.25, a_view, b_view, Par::Seq, &mut ws)
                    .unwrap();
                gemmt_upper_into(-0.5, c_up.as_mut(), 1.25, a_view, b_view, Par::Seq, &mut ws)
                    .unwrap();

                for j in 0..n {
                    for i in 0..n {
                        if i >= j {
                            assert!(
                                (c_lo[(i, j)] - full[(i, j)]).abs() <= 1e-12,
                                "lower mismatch at ({i}, {j}) for n={n}, k={k}"
                            );
                        } else {
                            assert_eq!(c_lo[(i, j)].to_bits(), sentinel.to_bits());
                        }
                        if i <= j {
                            assert!(
                                (c_up[(i, j)] - full[(i, j)]).abs() <= 1e-12,
                                "upper mismatch at ({i}, {j}) for n={n}, k={k}"
                            );
                        } else {
                            assert_eq!(c_up[(i, j)].to_bits(), sentinel.to_bits());
                        }
                    }
                }
            }

            // `beta == 0.0` ignores pre-existing NaNs in the active triangle while preserving opposite NaNs.
            let mut dirty_lo = Mat::from_fn(n, n, |_, _| sentinel);
            let mut dirty_up = Mat::from_fn_row_major(n, n, |_, _| sentinel);
            let mut full_zero = Mat::zeros(n, n);
            gemm_into(
                0.0,
                full_zero.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let bytes = gemmt_workspace_bytes(n, k, Par::Seq).unwrap();
            let mut frame_ws = Workspace::with_capacity_bytes(bytes).unwrap();
            gemmt_lower_into_with_frame(
                0.0,
                dirty_lo.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                frame_ws.scope(),
            )
            .unwrap();
            gemmt_upper_into_with_frame(
                0.0,
                dirty_up.as_mut(),
                1.0,
                a_cm.as_ref(),
                b_cm.as_ref(),
                Par::Seq,
                frame_ws.scope(),
            )
            .unwrap();
            for j in 0..n {
                for i in 0..n {
                    if i >= j {
                        assert!((dirty_lo[(i, j)] - full_zero[(i, j)]).abs() <= 1e-12);
                    } else {
                        assert_eq!(dirty_lo[(i, j)].to_bits(), sentinel.to_bits());
                    }
                    if i <= j {
                        assert!((dirty_up[(i, j)] - full_zero[(i, j)]).abs() <= 1e-12);
                    } else {
                        assert_eq!(dirty_up[(i, j)].to_bits(), sentinel.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn gemmt_thread_determinism_and_frame_preflight_atomicity() {
        let (n, k) = if cfg!(miri) { (21, 19) } else { (145, 73) };
        let a = Mat::from_fn(n, k, |i, p| {
            ((i * 11 + p * 3 + 1) % 37) as f64 * 0.0625 - 1.0
        });
        let b = Mat::from_fn(k, n, |p, j| {
            ((p * 7 + j * 5 + 2) % 41) as f64 * 0.0625 - 1.25
        });
        let c0 = Mat::from_fn(n, n, |i, j| ((i + j * 3) % 19) as f64 * 0.125 - 0.75);

        let mut lo_seq = c0.clone();
        let mut up_seq = c0.to_row_major();
        let mut ws = Workspace::new();
        gemmt_lower_into(
            0.5,
            lo_seq.as_mut(),
            -0.75,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        gemmt_upper_into(
            0.5,
            up_seq.as_mut(),
            -0.75,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();

        for par in [Par::Threads(2), Par::Threads(4), Par::Auto] {
            let bytes = gemmt_workspace_bytes(n, k, par).unwrap();
            let mut fws = Workspace::with_capacity_bytes(bytes).unwrap();
            let mut lo_par = c0.clone();
            let mut up_par = c0.to_row_major();
            gemmt_lower_into_with_frame(
                0.5,
                lo_par.as_mut(),
                -0.75,
                a.as_ref(),
                b.as_ref(),
                par,
                fws.scope(),
            )
            .unwrap();
            gemmt_upper_into_with_frame(
                0.5,
                up_par.as_mut(),
                -0.75,
                a.as_ref(),
                b.as_ref(),
                par,
                fws.scope(),
            )
            .unwrap();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(lo_par[(i, j)].to_bits(), lo_seq[(i, j)].to_bits());
                    assert_eq!(up_par[(i, j)].to_bits(), up_seq[(i, j)].to_bits());
                }
            }
        }

        // Strided operands exceeding small-matrix stack bounds must fail closed on an empty frame
        // without mutating `C`.
        {
            let (np, kp) = if cfg!(miri) { (49, 17) } else { (n, k) };
            let mut pad_a = vec![1.0_f64; (2 * np + 1) * (2 * kp + 1)];
            pad_a[0] = 2.0;
            let a_strided = MatRef::from_strided_slice(&pad_a, np, kp, 2, 2 * np + 1).unwrap();
            let b_pack = Mat::from_fn(kp, np, |p, j| ((p + j) % 7) as f64 * 0.25);
            let c_pack0 = Mat::from_fn(np, np, |i, j| (i + j) as f64 + 1.0);
            let mut c_untouched = c_pack0.clone();
            let mut empty_ws = Workspace::new();
            assert!(matches!(
                gemmt_lower_into_with_frame(
                    1.0,
                    c_untouched.as_mut(),
                    1.0,
                    a_strided,
                    b_pack.as_ref(),
                    Par::Seq,
                    empty_ws.scope(),
                ),
                Err(Error::AllocationFailed { .. })
            ));
            assert_eq!(c_untouched, c_pack0);
        }

        // Verify `gemmt_workspace_bytes` is monotone across all `n' <= n` and `k' <= k` and a
        // single pre-sized frame serves all smaller orders and layouts without error.
        let sample_ns: &[usize] = if cfg!(miri) {
            &[0, 1, 7, 16, 17, 21]
        } else {
            &[0, 1, 7, 16, 17, 24, 33, 64, 65, 129, 145]
        };
        let sample_ks: &[usize] = if cfg!(miri) {
            &[0, 1, 8, 16, 19]
        } else {
            &[0, 1, 8, 16, 17, 64, 73]
        };
        for par in [Par::Seq, Par::Threads(4), Par::Auto] {
            let max_b = gemmt_workspace_bytes(n, k, par).unwrap();
            let mut shared_ws = Workspace::with_capacity_bytes(max_b).unwrap();
            for (ni, &n1) in sample_ns.iter().enumerate() {
                for (ki, &k1) in sample_ks.iter().enumerate() {
                    let b1 = gemmt_workspace_bytes(n1, k1, par).unwrap();
                    assert!(b1 <= max_b, "non-monotone workspace at ({n1}, {k1})");
                    if ni > 0 {
                        let b_prev = gemmt_workspace_bytes(sample_ns[ni - 1], k1, par).unwrap();
                        assert!(b_prev <= b1);
                    }
                    if ki > 0 {
                        let b_prev = gemmt_workspace_bytes(n1, sample_ks[ki - 1], par).unwrap();
                        assert!(b_prev <= b1);
                    }
                    let a_sub = a.as_ref().submatrix(0, 0, n1, k1).unwrap();
                    let b_sub = b.as_ref().submatrix(0, 0, k1, n1).unwrap();
                    let mut c_sub = Mat::zeros_row_major(n1, n1);
                    gemmt_lower_into_with_frame(
                        0.0,
                        c_sub.as_mut(),
                        1.0,
                        a_sub,
                        b_sub,
                        par,
                        shared_ws.scope(),
                    )
                    .unwrap();
                    gemmt_upper_into_with_frame(
                        0.5,
                        c_sub.as_mut(),
                        -1.0,
                        a_sub,
                        b_sub,
                        par,
                        shared_ws.scope(),
                    )
                    .unwrap();
                }
            }
        }
    }

    #[test]
    fn gemmt_fail_closed_validation_and_exact_overflow_recovery() {
        let mut ws = Workspace::new();
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 99);
        let a = Mat::from_row_major_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let b = Mat::from_row_major_slice(&[5.0, 6.0, 7.0, 8.0], 2, 2).unwrap();
        let mut c = Mat::from_row_major_slice(&[1.0, sentinel, 2.0, 3.0], 2, 2).unwrap();
        let c_ref = c.as_ref();
        let before_bits: Vec<u64> = (0..2)
            .flat_map(|j| (0..2).map(move |i| c_ref[(i, j)].to_bits()))
            .collect();

        // Dimension mismatches
        let rect_c = Mat::zeros(2, 3);
        let mut rect_c = rect_c;
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                rect_c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            gemmt_upper_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref().subrows(0, 1).unwrap(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref().subcols(0, 1).unwrap(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::DimensionMismatch { .. })
        ));

        // Broadcast size overflow
        let huge = MatRef::from_strided_slice(&[1.0], 2, usize::MAX, 0, 0).unwrap();
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                c.as_mut(),
                0.0,
                huge,
                huge.transpose(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::InvalidInput { .. })
        ));

        // Canonical column-major NonFiniteInput index on `a`, `b`, and active triangle of `c`
        let mut bad_a = a.to_row_major();
        bad_a[(1, 0)] = f64::NAN; // col-major index = 0 * 2 + 1 = 1
        assert_eq!(
            gemmt_upper_into(
                0.0,
                c.as_mut(),
                1.0,
                bad_a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "a".to_owned(),
                index: 1,
            })
        );
        let mut bad_b = b.to_row_major();
        bad_b[(0, 1)] = f64::INFINITY; // col-major index = 1 * 2 + 0 = 2
        assert_eq!(
            gemmt_upper_into(
                0.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                bad_b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "b".to_owned(),
                index: 2,
            })
        );
        // `c[(0, 1)]` is `sentinel` (NaN): ignored by `gemmt_lower_into`, rejected at index 2 by `gemmt_upper_into` when `beta != 0`!
        assert_eq!(
            gemmt_upper_into(
                1.0,
                c.as_mut(),
                1.0,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws
            ),
            Err(Error::NonFiniteInput {
                name: "c".to_owned(),
                index: 2,
            })
        );
        let c_ref = c.as_ref();
        let after_bits: Vec<u64> = (0..2)
            .flat_map(|j| (0..2).map(move |i| c_ref[(i, j)].to_bits()))
            .collect();
        assert_eq!(after_bits, before_bits);

        // `alpha == 0.0` ignores poisoned `a` and `b`, scaling only the active triangle.
        gemmt_lower_into(
            2.0,
            c.as_mut(),
            0.0,
            bad_a.as_ref(),
            bad_b.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!((c[(0, 0)], c[(1, 0)], c[(1, 1)]), (2.0, 4.0, 6.0));
        assert_eq!(c[(0, 1)].to_bits(), sentinel.to_bits());

        // Exact super-MAX cancellation recovery & atomic overflow rejection
        let u = f64::from_bits(1);
        let a_ext =
            Mat::from_row_major_slice(&[f64::MAX, u, -f64::MAX, 0.0, 1.0, 0.0], 2, 3).unwrap();
        let b_ext = Mat::from_row_major_slice(&[2.0, 0.0, 1.0, 1.0, 2.0, 0.0], 3, 2).unwrap();
        let mut c_ext = Mat::from_row_major_slice(&[0.0, sentinel, 0.0, 0.0], 2, 2).unwrap();
        gemmt_lower_into(
            0.0,
            c_ext.as_mut(),
            1.0,
            a_ext.as_ref(),
            b_ext.as_ref(),
            Par::Seq,
            &mut ws,
        )
        .unwrap();
        assert_eq!(c_ext[(0, 0)].to_bits(), u.to_bits());
        assert_eq!(c_ext[(1, 0)], 1.0);
        assert_eq!(c_ext[(1, 1)], 1.0);
        assert_eq!(c_ext[(0, 1)].to_bits(), sentinel.to_bits());

        // Late-entry overflow in `(1, 1)` leaves `(0, 0)` untouched!
        let a_ovf = Mat::from_row_major_slice(&[1.0, f64::MAX], 2, 1).unwrap();
        let b_ovf = Mat::from_row_major_slice(&[1.0, 2.0], 1, 2).unwrap();
        let saved_ext = c_ext.clone();
        assert!(matches!(
            gemmt_lower_into(
                0.0,
                c_ext.as_mut(),
                1.0,
                a_ovf.as_ref(),
                b_ovf.as_ref(),
                Par::Seq,
                &mut ws,
            ),
            Err(Error::NumericalInstability { .. })
        ));
        assert_eq!(c_ext[(0, 0)].to_bits(), saved_ext[(0, 0)].to_bits());
        assert_eq!(c_ext[(0, 1)].to_bits(), sentinel.to_bits());
    }
}
