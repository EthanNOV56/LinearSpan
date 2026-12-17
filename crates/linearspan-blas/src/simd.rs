//! Runtime SIMD dispatch seam for `linearspan-blas`.
//!
//! When the default `simd` feature is enabled on `x86_64` and the host CPU supports AVX2+FMA
//! (`is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`), Level-1 and Level-3
//! hot paths route to the register-tiled `8 x 6` BLIS microkernels and 4-YMM FMA inner product.
//! On CPUs without AVX2+FMA, on non-`x86_64` targets (until `aarch64` NEON / `x86_64` AVX-512
//! backends are plugged in here), or when built with `--no-default-features`, every hook falls
//! back cleanly to the 100% pure-safe `f64::mul_add` scalar reference implementation.

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod packing;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2;

use linearspan_core::{MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

use crate::blas3::{
    gemm_scalar_into, gemm_scalar_into_with_frame, gram_xtwx_scalar_into, syrk_scalar_into,
};

/// Elements of `f64` scratch required per parallel slab by the active SIMD backend for `(m, n, k)`
/// (`0` when `simd` is disabled or when `(m, n, k)` uses the zero-workspace small-matrix path).
#[inline]
#[must_use]
pub(crate) const fn simd_single_slab_scratch_elems(m: usize, n: usize, k: usize) -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if packing::is_small_gemm(m, n, k) {
            0
        } else {
            packing::blis_single_slab_scratch_elems(m, n, k)
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    {
        let _ = (m, n, k);
        0
    }
}

/// Pure-safe 4-way `f64::mul_add` scalar reference inner product.
///
/// Caller must ensure `a.len() == b.len()`.
#[inline]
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

/// Dispatch hook for equal-length `f64` Euclidean inner product.
///
/// Caller must ensure `a.len() == b.len()`.
#[inline]
#[must_use]
pub(crate) fn dot_dispatch(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::dot_avx2(a, b);
        }
    }
    dot_scalar_4way(a, b)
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
        if x86_avx2::has_avx2_fma() {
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
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::gram_xtwx_avx2(out, x, weights, par, ws);
        }
    }
    gram_xtwx_scalar_into(out, x, weights, par, ws)
}
