//! Runtime SIMD dispatch seam for `linearspan-blas`.
//!
//! When the default `simd` feature is enabled on `x86_64` and the host CPU supports AVX2+FMA
//! (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`), Level-1 through
//! Level-3 kernels can use the AVX2 backend.
//! On CPUs without AVX2+FMA, on non-`x86_64` targets (until `aarch64` NEON / `x86_64` AVX-512
//! backends are plugged in here), or when built with `--no-default-features`, every hook falls
//! back cleanly to the 100% pure-safe `f64::mul_add` scalar reference implementation.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod packing;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod stream;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2_blas12;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2_direct;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2_eft;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2_small;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2::{has_avx2_fma, try_gemm_fused_checked};
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
pub(crate) const fn has_avx2_fma() -> bool {
    false
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::with_fma;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::{
    try_checked_gemv, try_gemv_avx2, try_ger_avx2, try_symv_lower_avx2,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_direct::{try_checked_stream, try_trsm_panel};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_eft::{
    add_slices_dispatch, add_sub_in_place_dispatch, sub_slices_dispatch, try_axpy_mixed_avx2,
    try_commit_binary_mixed_avx2, try_compensated_gemv_avx2, try_dot2_4way_avx2,
    try_dot2_accum_chunks_avx2, try_dot2_weighted_4way_avx2, try_fused_binary_alloc_avx2,
    try_slice_exp_lt_avx2, try_slices_exp_lt2_avx2, try_sym_eft_segment_avx2,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_small::try_overwrite;

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use crate::blas3::{
    gemm_scalar_into, gemm_scalar_into_with_frame, gram_xtwx_scalar_into, syrk_scalar_into,
};

/// Each GEMM depth panel starts at zero and is added to the output
/// once. Scalar and SIMD kernels must agree on this rounding boundary.
pub(crate) const PRODUCT_DEPTH: usize = if cfg!(miri) { 16 } else { 256 };

/// The right-side triangular panel fits its 6-column coefficient strips
/// on the stack up to this order.
pub(crate) const TRSM_PANEL_MAX: usize = 64;

/// The scalar fallback always uses the canonical validation and packing.
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_overwrite(
    _: f64,
    _: &mut MatMut<'_, f64>,
    _: f64,
    _: MatRef<'_, f64>,
    _: Option<MatRef<'_, f64>>,
) -> bool {
    false
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_dot2_4way_avx2(_: &[f64], _: &[f64]) -> Option<(f64, f64)> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_dot2_accum_chunks_avx2(
    _: &mut [f64; 4],
    _: &mut [f64; 4],
    _: &mut [f64; 4],
    _: &[[f64; 4]],
    _: &[[f64; 4]],
) -> bool {
    false
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_dot2_weighted_4way_avx2(
    _: &[f64],
    _: &[f64],
    _: &[f64],
) -> Option<(f64, f64, bool)> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_compensated_gemv_avx2(
    _: MatRef<'_, f64>,
    _: f64,
    _: &[f64],
    _: f64,
    _: &mut [f64],
    _: impl Fn(usize, f64) -> Result<f64>,
) -> Result<bool> {
    Ok(false)
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_sym_eft_segment_avx2(
    _: f64,
    _: f64,
    _: &[f64],
    _: &[f64],
    _: &mut [f64],
    _: &mut [f64],
    _: &mut [f64],
) -> Option<(f64, f64, f64)> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_slice_exp_lt_avx2(_: &[f64], _: u32) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_slices_exp_lt2_avx2(_: &[f64], _: u32, _: &[f64], _: u32) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn add_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = x[0] + y[0];
        d[1] = x[1] + y[1];
        d[2] = x[2] + y[2];
        d[3] = x[3] + y[3];
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = x + y;
    }
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn sub_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for ((d, x), y) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = x[0] - y[0];
        d[1] = x[1] - y[1];
        d[2] = x[2] - y[2];
        d[3] = x[3] - y[3];
    }
    for ((d, &x), &y) in rd.iter_mut().zip(ra).zip(rb) {
        *d = x - y;
    }
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn add_sub_in_place_dispatch<const SUB: bool>(dst: &mut [f64], rhs: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (cr, rr) = rhs.as_chunks::<4>();
    for (d, r) in cd.iter_mut().zip(cr) {
        if SUB {
            d[0] -= r[0];
            d[1] -= r[1];
            d[2] -= r[2];
            d[3] -= r[3];
        } else {
            d[0] += r[0];
            d[1] += r[1];
            d[2] += r[2];
            d[3] += r[3];
        }
    }
    for (d, &r) in rd.iter_mut().zip(rr) {
        if SUB {
            *d -= r;
        } else {
            *d += r;
        }
    }
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_fused_binary_alloc_avx2(_: &mut [f64], _: &[f64], _: &[f64], _: bool) -> bool {
    false
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_commit_binary_mixed_avx2(
    _: &mut MatMut<'_, f64>,
    _: MatRef<'_, f64>,
    _: MatRef<'_, f64>,
    _: bool,
) -> bool {
    false
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_axpy_mixed_avx2(_: f64, _: MatRef<'_, f64>, _: &mut MatMut<'_, f64>) -> bool {
    false
}

#[inline]
pub(crate) fn mirror_lower_to_upper_fast(m: &mut MatMut<'_, f64>) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        packing::mirror_lower_to_upper(m);
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        let n = m.nrows();
        for j in 0..n {
            for i in (j + 1)..n {
                let v = m[(i, j)];
                m[(j, i)] = v;
            }
        }
    }
}

/// A positive result certifies finite active entries. An unsupported layout
/// or CPU falls through to the canonical validator.
#[inline]
pub(crate) fn scan_fast_path<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if a.nrows().saturating_mul(a.ncols()) >= 64 {
        return x86_avx2_blas12::scan_fast_path::<PRODUCTS>(a, lower);
    }
    let _ = (a, lower);
    false
}

/// Upper bound for all SIMD packing buffers, including both output layouts.
/// A small GEMM uses the stack. The number of SIMD slabs can be smaller
/// than the scalar fallback because one SIMD worker covers more cells.
#[inline]
#[must_use]
pub(crate) fn simd_scratch_elems(m: usize, n: usize, k: usize, par: Par, symmetric: bool) -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        // A shallow SYRK may still pack panels even for k <= 16.
        let small = if symmetric {
            packing::is_small_symmetric(n, k)
        } else {
            packing::is_small_gemm(m, n, k)
        };
        if small {
            return 0;
        }
        #[cfg(feature = "rayon")]
        let count = if symmetric {
            packing::resolve_lower_slabs(n, k, par, n)
        } else {
            packing::resolve_blis_par_slabs(m, n, k, false, par, m.max(n))
        };
        #[cfg(not(feature = "rayon"))]
        let count = {
            let _ = par;
            1
        };
        // At most 32 slabs, each bounded by (MC + NC) * KC elements.
        count * packing::blis_single_slab_scratch_elems(m, n, k)
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        let _ = (m, n, k, par, symmetric);
        0
    }
}

/// Pure-safe 4-way `f64::mul_add` scalar reference inner product.
///
/// Caller must ensure `a.len() == b.len()`.
// In a dispatched build, inlining the scalar loop makes the SIMD path
// save the fallback's registers even when AVX2 and FMA are available.
#[cfg_attr(all(feature = "simd", target_arch = "x86_64"), cold)]
#[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), inline)]
#[must_use]
pub(crate) fn dot_scalar_4way(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 = ca[0].mul_add(cb[0], s0);
        s1 = ca[1].mul_add(cb[1], s1);
        s2 = ca[2].mul_add(cb[2], s2);
        s3 = ca[3].mul_add(cb[3], s3);
    }

    let mut rem = 0.0_f64;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        rem = x.mul_add(y, rem);
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

#[inline]
pub(crate) fn axpy_scalar_4way(alpha: f64, x: &[f64], y: &mut [f64]) {
    let (chunks_x, rem_x) = x.as_chunks::<4>();
    let (chunks_y, rem_y) = y.as_chunks_mut::<4>();
    for (cx, cy) in chunks_x.iter().zip(chunks_y.iter_mut()) {
        cy[0] = alpha.mul_add(cx[0], cy[0]);
        cy[1] = alpha.mul_add(cx[1], cy[1]);
        cy[2] = alpha.mul_add(cx[2], cy[2]);
        cy[3] = alpha.mul_add(cx[3], cy[3]);
    }
    for (&xv, yv) in rem_x.iter().zip(rem_y.iter_mut()) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

#[inline]
pub(crate) fn scal_scalar_4way(alpha: f64, x: &mut [f64]) {
    let (chunks, rem) = x.as_chunks_mut::<4>();
    for c in chunks {
        c[0] *= alpha;
        c[1] *= alpha;
        c[2] *= alpha;
        c[3] *= alpha;
    }
    for v in rem {
        *v *= alpha;
    }
}

/// Dispatch hook for general matrix-matrix multiplication $C \leftarrow \beta C + \alpha A B$.
///
/// Caller must ensure dimensions are already validated (`c` is `m x n`, `a` is `m x k`,
/// `b` is `k x n`).
#[inline]
pub(crate) fn gemm_dispatch(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::gemm_avx2(beta, c, alpha, a, b, par, ws);
        }
    }
    gemm_scalar_into(beta, c, alpha, a, b, par, ws)
}

/// Dispatch hook for general matrix-matrix multiplication using a pre-scoped [`WorkspaceFrame`].
///
/// Caller must ensure dimensions are already validated and `frame` holds at least
/// [`crate::blas3::gemm_workspace_bytes`] bytes.
#[inline]
pub(crate) fn gemm_dispatch_with_frame(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::gemm_avx2_with_frame(beta, c, alpha, a, b, par, frame);
        }
    }
    gemm_scalar_into_with_frame(beta, c, alpha, a, b, par, frame)
}

/// Dispatch hook for symmetric rank-$k$ update $C \leftarrow \beta C + \alpha A A^\top$
/// producing a bitwise-symmetric output matrix.
///
/// Caller must ensure dimensions are already validated (`c` is `n x n`, `a` is `n x k`).
#[inline]
pub(crate) fn syrk_dispatch(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if let Some(gram) = x86_avx2_direct::GramAvx2::detect() {
            let mut c = c;
            if beta == 0.0 && alpha == 1.0 && gram.try_gram(c.reborrow_mut(), a, None, par, ws)? {
                return Ok(());
            }
            return x86_avx2::syrk_avx2(beta, c, alpha, a, par, ws);
        }
    }
    syrk_scalar_into(beta, c, alpha, a, par, ws)
}

/// Dispatch hook for fused weighted Gram matrix $C \leftarrow X^\top \operatorname{diag}(w) X$
/// with zero `n x p` `wx` matrix allocation and bitwise-symmetric output.
///
/// Caller must ensure dimensions and input finiteness are already validated (`x` is `n x p`,
/// `weights.len() == n`, `out` is `p x p`).
#[inline]
pub(crate) fn gram_xtwx_dispatch(
    out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if let Some(gram) = x86_avx2_direct::GramAvx2::detect() {
            let mut out = out;
            if gram.try_gram(out.reborrow_mut(), x.transpose(), Some(weights), par, ws)? {
                return Ok(());
            }
            return x86_avx2::gram_xtwx_avx2(out, x, weights, par, ws);
        }
    }
    gram_xtwx_scalar_into(out, x, weights, par, ws)
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
pub(crate) use dot_scalar_4way as dot_dispatch;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::dot_avx2 as dot_dispatch;

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
pub(crate) use axpy_scalar_4way as axpy_dispatch;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::axpy_avx2 as axpy_dispatch;

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
pub(crate) use scal_scalar_4way as scal_dispatch;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::scal_avx2 as scal_dispatch;

#[inline]
pub(crate) fn syrk_lower_dispatch(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::syrk_lower_avx2(beta, c, alpha, a, par, ws);
        }
    }
    crate::blas3::syrk_lower_scalar_into(beta, c, alpha, a, par, ws)
}

#[inline]
pub(crate) fn syr2k_lower_dispatch(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::syr2k_lower_avx2(beta, c, alpha, a, b, par, ws);
        }
    }
    crate::blas3::syr2k_lower_scalar_into(beta, c, alpha, a, b, par, ws)
}
