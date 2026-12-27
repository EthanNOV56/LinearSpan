//! Runtime SIMD dispatch seam for `linearspan-blas`.
//!
//! When the default `simd` feature is enabled:
//! - On `x86_64` hosts supporting AVX2+FMA (`is_x86_feature_detected!("avx2") &&
//!   is_x86_feature_detected!("fma")`), Level-1 through Level-3 kernels dispatch to the `8 x 6`
//!   AVX2+FMA backend.
//! - On `aarch64` hosts supporting NEON (`ASIMD`), Level-1 through Level-3 kernels dispatch to
//!   the 32-register `8 x 4` NEON backend.
//! - On CPUs without those vector extensions, on other architectures, or when built with
//!   `--no-default-features`, every hook falls back cleanly to the 100% pure-safe `f64::mul_add`
//!   scalar reference implementation.

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod packing;
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod packing_par;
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
mod x86_avx2_vec;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon_blas12;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2::{has_avx2_fma, try_gemm_fused_checked, try_gemmt_fused_checked};
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
pub(crate) const fn has_avx2_fma() -> bool {
    false
}
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_gemmt_fused_checked<const LOWER: bool>(
    _: f64,
    _: &mut linearspan_core::MatMut<'_, f64>,
    _: f64,
    _: linearspan_core::MatRef<'_, f64>,
    _: linearspan_core::MatRef<'_, f64>,
    _: linearspan_core::Par,
    _: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    false
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::with_fma;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::with_fma;
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn with_fma<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::{
    try_checked_gemv, try_gemv_avx2, try_ger_avx2, try_symv_lower_avx2,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_direct::{try_checked_stream, try_trsm_panel};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_eft::{
    try_axpy_mixed_avx2, try_commit_binary_mixed_avx2, try_compensated_gemv_avx2,
    try_dot2_4way_avx2, try_dot2_4way_parts_avx2, try_dot2_strided_avx2,
    try_dot2_weighted_4way_avx2, try_eval_sym_lower_window_eft_avx2,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_small::try_overwrite;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_vec::{
    add_slices_dispatch, add_sub_in_place_dispatch,
    hadamard_slices_avx2 as hadamard_slices_dispatch, scale_slices_avx2 as scale_slices_dispatch,
    sub_slices_dispatch, try_argmax_abs_avx2 as try_argmax_abs_simd,
    try_checked_binary_in_place_avx2 as try_checked_binary_in_place_simd,
    try_checked_binary_slices_avx2 as try_checked_binary_slices_simd,
    try_dot_f32_avx2 as try_dot_f32_simd, try_fused_binary_alloc_avx2,
    try_hadamard_checked_avx2 as try_hadamard_checked_simd,
    try_scale_checked_avx2 as try_scale_checked_simd, try_slice_exp_lt_avx2,
    try_slices_exp_lt2_avx2, try_transpose_col_to_row_avx2 as try_transpose_col_to_row_simd,
    try_xpby_checked_avx2 as try_xpby_checked_simd,
    widen_f32_slices_avx2 as widen_f32_slices_dispatch, xpby_slices_avx2 as xpby_slices_dispatch,
};

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::{
    add_slices_neon as add_slices_dispatch, add_sub_in_place_neon as add_sub_in_place_dispatch,
    hadamard_slices_neon as hadamard_slices_dispatch, scale_slices_neon as scale_slices_dispatch,
    sub_slices_neon as sub_slices_dispatch, try_argmax_abs_neon as try_argmax_abs_simd,
    try_dot_f32_neon as try_dot_f32_simd, try_gemv_neon,
    try_slice_exp_lt_neon as try_slice_exp_lt_avx2,
    try_slices_exp_lt2_neon as try_slices_exp_lt2_avx2,
    try_transpose_col_to_row_neon as try_transpose_col_to_row_simd,
    widen_f32_slices_neon as widen_f32_slices_dispatch, xpby_slices_neon as xpby_slices_dispatch,
};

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

/// The scalar/non-x86 fallback uses canonical validation and packing.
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
pub(crate) fn try_dot2_4way_parts_avx2(_: &[f64], _: &[f64]) -> Option<((f64, f64), f64)> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_dot2_strided_avx2(
    _: &[f64],
    _: usize,
    _: &[f64],
    _: usize,
    _: usize,
    _: usize,
) -> Option<((f64, f64), f64)> {
    None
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
#[allow(
    clippy::too_many_arguments,
    reason = "Matches the single-dispatch AVX2 windowed symmetric-lower EFT signature."
)]
pub(crate) fn try_eval_sym_lower_window_eft_avx2(
    _: MatRef<'_, f64>,
    _: f64,
    _: &[f64],
    _: f64,
    _: &[f64],
    _: usize,
    _: &mut [f64],
    _: &mut [f64],
    _: &mut [f64],
) -> bool {
    false
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_checked_binary_slices_simd<const SUB: bool>(
    _: &mut [f64],
    _: &[f64],
    _: &[f64],
) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_checked_binary_in_place_simd<const SUB: bool>(
    _: &mut [f64],
    _: &[f64],
) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_scale_checked_simd(_: &mut [f64], _: f64, _: &[f64]) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_hadamard_checked_simd(_: &mut [f64], _: &[f64], _: &[f64]) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_xpby_checked_simd(_: &[f64], _: f64, _: &mut [f64]) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn try_slice_exp_lt_avx2(_: &[f64], _: u32) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn try_slices_exp_lt2_avx2(_: &[f64], _: u32, _: &[f64], _: u32) -> Option<bool> {
    None
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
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

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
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

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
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

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn scale_slices_dispatch(dst: &mut [f64], alpha: f64, x: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (cx, rx) = x.as_chunks::<4>();
    for (d, vx) in cd.iter_mut().zip(cx) {
        d[0] = alpha * vx[0];
        d[1] = alpha * vx[1];
        d[2] = alpha * vx[2];
        d[3] = alpha * vx[3];
    }
    for (d, &v) in rd.iter_mut().zip(rx) {
        *d = alpha * v;
    }
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn hadamard_slices_dispatch(dst: &mut [f64], a: &[f64], b: &[f64]) {
    let (cd, rd) = dst.as_chunks_mut::<4>();
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for ((d, ua), vb) in cd.iter_mut().zip(ca).zip(cb) {
        d[0] = ua[0] * vb[0];
        d[1] = ua[1] * vb[1];
        d[2] = ua[2] * vb[2];
        d[3] = ua[3] * vb[3];
    }
    for ((d, &u), &v) in rd.iter_mut().zip(ra).zip(rb) {
        *d = u * v;
    }
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn xpby_slices_dispatch(x: &[f64], beta: f64, y: &mut [f64]) {
    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks_mut::<4>();
    for (vx, vy) in cx.iter().zip(cy.iter_mut()) {
        vy[0] = beta.mul_add(vy[0], vx[0]);
        vy[1] = beta.mul_add(vy[1], vx[1]);
        vy[2] = beta.mul_add(vy[2], vx[2]);
        vy[3] = beta.mul_add(vy[3], vx[3]);
    }
    for (&xi, yi) in rx.iter().zip(ry.iter_mut()) {
        *yi = beta.mul_add(*yi, xi);
    }
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn widen_f32_slices_dispatch(src: &[f32], dst: &mut [f64]) {
    let (cs, rs) = src.as_chunks::<4>();
    let (cd, rd) = dst.as_chunks_mut::<4>();
    for (s, d) in cs.iter().zip(cd.iter_mut()) {
        d[0] = f64::from(s[0]);
        d[1] = f64::from(s[1]);
        d[2] = f64::from(s[2]);
        d[3] = f64::from(s[3]);
    }
    for (&sv, dv) in rs.iter().zip(rd.iter_mut()) {
        *dv = f64::from(sv);
    }
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn try_dot_f32_simd(_: &[f32], _: &[f32]) -> Option<f64> {
    None
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn try_argmax_abs_simd(_: &[f64]) -> Option<Result<Option<usize>>> {
    None
}

#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn try_transpose_col_to_row_simd<
    T: linearspan_core::Float,
    U: linearspan_core::Float,
>(
    _: &[T],
    _: usize,
    _: usize,
    _: usize,
    _: &mut MatMut<'_, U>,
    _: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_fused_binary_alloc_avx2(
    _: &mut [f64],
    _: &[f64],
    _: &[f64],
    _: bool,
) -> Option<bool> {
    None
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
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        packing_par::mirror_lower_to_upper(m);
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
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

/// A positive result certifies finite active entries (`PRODUCTS = false`) or ordinary-range
/// active entries (`PRODUCTS = true`). An unsupported layout or CPU falls through cleanly.
#[inline]
pub(crate) fn scan_fast_path<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if a.nrows().saturating_mul(a.ncols()) >= 64 {
        return x86_avx2_blas12::scan_fast_path::<PRODUCTS>(a, lower);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if a.nrows().saturating_mul(a.ncols()) >= 32 {
        return aarch64_neon_blas12::scan_fast_path::<PRODUCTS>(a, lower);
    }
    let _ = (a, lower);
    false
}

/// Upper bound for all SIMD packing buffers, including both output layouts, parameterized by
/// the active target `(MR, NR)` microkernel tile (`8 x 6` on `x86_64`, `8 x 4` on `aarch64`).
#[inline]
#[must_use]
pub(crate) fn simd_scratch_elems(m: usize, n: usize, k: usize, par: Par, symmetric: bool) -> usize {
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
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
            packing_par::resolve_lower_slabs(n, k, par, n)
        } else {
            packing_par::resolve_blis_par_slabs(m, n, k, false, par, m.max(n))
        };
        #[cfg(not(feature = "rayon"))]
        let count = {
            let _ = par;
            1
        };
        count * packing::blis_single_slab_scratch_elems(m, n, k)
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (m, n, k, par, symmetric);
        0
    }
}

/// Pure-safe 4-way `f64::mul_add` scalar reference inner product.
#[cfg_attr(
    all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")),
    cold
)]
#[cfg_attr(
    not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
    inline
)]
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
    if x86_avx2::has_avx2_fma() {
        return x86_avx2::gemm_avx2(beta, c, alpha, a, b, par, ws);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::gemm_neon(beta, c, alpha, a, b, par, ws);
    }
    gemm_scalar_into(beta, c, alpha, a, b, par, ws)
}

/// Returns `true` when the active target provides a hardware SIMD BLAS-3 macro-kernel.
#[inline]
#[must_use]
pub(crate) fn has_simd_blas3() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        x86_avx2::has_avx2_fma()
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        aarch64_neon::has_neon()
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        false
    }
}

/// Dispatch hook for native BLIS triangular matrix-matrix multiplication using a pre-scoped
/// [`WorkspaceFrame`] when [`has_simd_blas3`] is `true`.
#[inline]
pub(crate) fn gemmt_simd_with_frame<const LOWER: bool>(
    beta: f64,
    c: MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    frame: WorkspaceFrame<'_>,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if x86_avx2::has_avx2_fma() {
        return x86_avx2::gemmt_avx2_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::gemmt_neon_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame);
    }
    let _ = (beta, c, alpha, a, b, par, frame);
    Ok(())
}

/// Dispatch hook for general matrix-matrix multiplication using a pre-scoped [`WorkspaceFrame`].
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
    if x86_avx2::has_avx2_fma() {
        return x86_avx2::gemm_avx2_with_frame(beta, c, alpha, a, b, par, frame);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::gemm_neon_with_frame(beta, c, alpha, a, b, par, frame);
    }
    gemm_scalar_into_with_frame(beta, c, alpha, a, b, par, frame)
}

/// Dispatch hook for symmetric rank-$k$ update $C \leftarrow \beta C + \alpha A A^\top$
/// producing a bitwise-symmetric output matrix.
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
    if let Some(gram) = x86_avx2_direct::GramAvx2::detect() {
        let mut c = c;
        if beta == 0.0 && alpha == 1.0 && gram.try_gram(c.reborrow_mut(), a, None, par, ws)? {
            return Ok(());
        }
        return x86_avx2::syrk_avx2(beta, c, alpha, a, par, ws);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::syrk_neon(beta, c, alpha, a, par, ws);
    }
    syrk_scalar_into(beta, c, alpha, a, par, ws)
}

/// Dispatch hook for fused weighted Gram matrix $C \leftarrow X^\top \operatorname{diag}(w) X$.
#[inline]
pub(crate) fn gram_xtwx_dispatch(
    out: MatMut<'_, f64>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    par: Par,
    ws: &mut Workspace,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(gram) = x86_avx2_direct::GramAvx2::detect() {
        let mut out = out;
        if gram.try_gram(out.reborrow_mut(), x.transpose(), Some(weights), par, ws)? {
            return Ok(());
        }
        return x86_avx2::gram_xtwx_avx2(out, x, weights, par, ws);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::gram_xtwx_neon(out, x, weights, par, ws);
    }
    gram_xtwx_scalar_into(out, x, weights, par, ws)
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::dot_neon as dot_dispatch;
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(crate) use dot_scalar_4way as dot_dispatch;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::dot_avx2 as dot_dispatch;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::axpy_neon as axpy_dispatch;
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(crate) use axpy_scalar_4way as axpy_dispatch;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::axpy_avx2 as axpy_dispatch;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::scal_neon as scal_dispatch;
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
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
    if x86_avx2::has_avx2_fma() {
        return x86_avx2::syrk_lower_avx2(beta, c, alpha, a, par, ws);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::syrk_lower_neon(beta, c, alpha, a, par, ws);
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
    if x86_avx2::has_avx2_fma() {
        return x86_avx2::syr2k_lower_avx2(beta, c, alpha, a, b, par, ws);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    if aarch64_neon::has_neon() {
        return aarch64_neon::syr2k_lower_neon(beta, c, alpha, a, b, par, ws);
    }
    crate::blas3::syr2k_lower_scalar_into(beta, c, alpha, a, b, par, ws)
}
