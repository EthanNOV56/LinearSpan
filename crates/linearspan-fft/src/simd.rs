//! Pure-safe runtime SIMD dispatch seam and portable L2 cache discovery for `linearspan-fft`.
//!
//! When built with `--no-default-features`, none of the allowlisted `simd/*` backend modules
//! are compiled and every hook resolves directly to the 100% pure-safe `f64::mul_add` scalar
//! reference implementation.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512;

use crate::stockham::{
    deinterleave_pairs_scalar, interleave_pairs_scaled_scalar, pointwise_mul_split_scalar,
    scale_in_place_scalar, stockham_stage_1d_scalar, stockham_stage_batched_range_scalar,
    transpose_split_scalar,
};
use crate::twiddle::StageTwiddles;

/// Portable default L2 cache capacity per thread when CPUID discovery is unavailable.
pub(crate) const DEFAULT_L2_BYTES: usize = 256 * 1024;

/// Minimum clamped L2 capacity (`128 KiB`).
#[cfg(all(feature = "simd", target_arch = "x86_64", not(miri)))]
pub(crate) const MIN_L2_BYTES: usize = 128 * 1024;

/// Maximum clamped L2 capacity (`16 MiB`).
#[cfg(all(feature = "simd", target_arch = "x86_64", not(miri)))]
pub(crate) const MAX_L2_BYTES: usize = 16 * 1024 * 1024;

/// Discover per-thread L2 cache capacity in bytes without host-specific hardcoding.
#[inline]
#[must_use]
pub(crate) fn detect_l2_bytes() -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64", not(miri)))]
    {
        x86_avx2::detect_l2_bytes()
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", not(miri))))]
    {
        DEFAULT_L2_BYTES
    }
}

/// Active SIMD lane width in `f64` elements (`8` AVX-512, `4` AVX2, `2` NEON, `1` Scalar).
#[inline]
#[must_use]
pub(crate) fn simd_width() -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() {
            return 8;
        }
        if x86_avx2::has_avx2_fma() {
            return 4;
        }
        1
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() {
            return 2;
        }
        1
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        1
    }
}

/// Dispatch one 1D Split-Complex Stockham stage across the best available runtime ISA.
#[inline]
pub(crate) fn stockham_stage_1d(
    stage: &StageTwiddles,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && stage.l >= 8 {
            x86_avx512::stockham_stage_1d_avx512(stage, src_re, src_im, dst_re, dst_im);
            return;
        }
        if x86_avx2::has_avx2_fma() && (stage.l >= 4 || (stage.l == 1 && stage.m >= 4)) {
            x86_avx2::stockham_stage_1d_avx2(stage, src_re, src_im, dst_re, dst_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && stage.l >= 2 {
            aarch64_neon::stockham_stage_1d_neon(stage, src_re, src_im, dst_re, dst_im);
            return;
        }
    }
    stockham_stage_1d_scalar(stage, src_re, src_im, dst_re, dst_im);
}

/// Dispatch one `width`-column row-major Split-Complex Stockham stage across the best ISA.
#[inline]
pub(crate) fn stockham_stage_batched(
    stage: &StageTwiddles,
    width: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && width >= 8 {
            x86_avx512::stockham_stage_batched_avx512(stage, width, src_re, src_im, dst_re, dst_im);
            return;
        }
        if x86_avx2::has_avx2_fma() && width >= 4 {
            x86_avx2::stockham_stage_batched_avx2(stage, width, src_re, src_im, dst_re, dst_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && width >= 2 {
            aarch64_neon::stockham_stage_batched_neon(stage, width, src_re, src_im, dst_re, dst_im);
            return;
        }
    }
    stockham_stage_batched_range_scalar(stage, width, 0, width, src_re, src_im, dst_re, dst_im);
}

/// Dispatch a paired split-complex `(nrows, ncols) -> (ncols, nrows)` strided tile transpose.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Paired split-complex strided tile transpose takes real and imaginary source/destination planes with strides and dimensions."
)]
pub(crate) fn transpose_split_tile(
    src_re: &[f64],
    src_im: &[f64],
    src_stride: usize,
    dst_re: &mut [f64],
    dst_im: &mut [f64],
    dst_stride: usize,
    nrows: usize,
    ncols: usize,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && nrows >= 8 && ncols >= 8 {
            x86_avx512::transpose_split_avx512(
                src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
            );
            return;
        }
        if x86_avx2::has_avx2_fma() && nrows >= 4 && ncols >= 4 {
            x86_avx2::transpose_split_avx2(
                src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
            );
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && nrows >= 2 && ncols >= 2 {
            aarch64_neon::transpose_split_neon(
                src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
            );
            return;
        }
    }
    transpose_split_scalar(
        src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
    );
}

/// Dispatch pointwise complex multiplication `(a_re + i a_im) * (b_re + i b_im)`.
#[inline]
pub(crate) fn pointwise_mul_split(
    a_re: &[f64],
    a_im: &[f64],
    b_re: &[f64],
    b_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let n = out_re.len();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && n >= 8 {
            x86_avx512::pointwise_mul_split_avx512(a_re, a_im, b_re, b_im, out_re, out_im);
            return;
        }
        if x86_avx2::has_avx2_fma() && n >= 4 {
            x86_avx2::pointwise_mul_split_avx2(a_re, a_im, b_re, b_im, out_re, out_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && n >= 2 {
            aarch64_neon::pointwise_mul_split_neon(a_re, a_im, b_re, b_im, out_re, out_im);
            return;
        }
    }
    let _ = n;
    pointwise_mul_split_scalar(a_re, a_im, b_re, b_im, out_re, out_im);
}

/// Dispatch in-place scaling `buf[i] *= alpha`.
#[inline]
pub(crate) fn scale_in_place(buf: &mut [f64], alpha: f64) {
    if alpha == 1.0 {
        return;
    }
    let n = buf.len();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && n >= 8 {
            x86_avx512::scale_in_place_avx512(buf, alpha);
            return;
        }
        if x86_avx2::has_avx2_fma() && n >= 4 {
            x86_avx2::scale_in_place_avx2(buf, alpha);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && n >= 2 {
            aarch64_neon::scale_in_place_neon(buf, alpha);
            return;
        }
    }
    let _ = n;
    scale_in_place_scalar(buf, alpha);
}

/// Dispatch pair deinterleaving `src[2*m] -> out_re[m]`, `src[2*m+1] -> out_im[m]`.
#[inline]
pub(crate) fn deinterleave_pairs(src: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
    let h = out_re.len();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && h >= 8 {
            x86_avx512::deinterleave_pairs_avx512(src, out_re, out_im);
            return;
        }
        if x86_avx2::has_avx2_fma() && h >= 4 {
            x86_avx2::deinterleave_pairs_avx2(src, out_re, out_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && h >= 2 {
            aarch64_neon::deinterleave_pairs_neon(src, out_re, out_im);
            return;
        }
    }
    let _ = h;
    deinterleave_pairs_scalar(src, out_re, out_im);
}

/// Dispatch scaled pair interleaving `dst[2*m] = beta * in_re[m]`, `dst[2*m+1] = beta * in_im[m]`.
#[inline]
pub(crate) fn interleave_pairs_scaled(in_re: &[f64], in_im: &[f64], beta: f64, dst: &mut [f64]) {
    let h = in_re.len();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && h >= 8 {
            x86_avx512::interleave_pairs_scaled_avx512(in_re, in_im, beta, dst);
            return;
        }
        if x86_avx2::has_avx2_fma() && h >= 4 {
            x86_avx2::interleave_pairs_scaled_avx2(in_re, in_im, beta, dst);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && h >= 2 {
            aarch64_neon::interleave_pairs_scaled_neon(in_re, in_im, beta, dst);
            return;
        }
    }
    let _ = h;
    interleave_pairs_scaled_scalar(in_re, in_im, beta, dst);
}
