//! Pure-safe runtime SIMD dispatch seam and portable L2 cache discovery for `linearspan-fft`.
//!
//! When built with `--no-default-features`, none of the allowlisted `simd/*` backend modules
//! are compiled and every hook resolves directly to the 100% pure-safe `f64::mul_add` scalar
//! reference implementation.

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon_tile;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx2_tile;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512_tile;

use crate::stockham::{
    bailey_twiddle_step_scalar, deinterleave_pairs_scalar, gather_cols_scalar,
    interleave_pairs_scaled_scalar, pointwise_mul_split_scalar, scale_in_place_scalar,
    scatter_cols_scaled_scalar, stockham_stage_1d_scalar, stockham_stage_batched_range_scalar,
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

/// Discover per-thread L2 cache budget in bytes (`core_l2 / sharing.max(2)` via CPUID on `x86_64`,
/// or `DEFAULT_L2_BYTES` fallback) without host-specific hardcoding.
#[inline]
#[must_use]
pub(crate) fn detect_l2_bytes() -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64", not(miri)))]
    {
        x86_avx2_tile::detect_l2_bytes()
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", not(miri))))]
    {
        DEFAULT_L2_BYTES
    }
}

/// L2 working-set budget in bytes for adaptive tile-batched multi-column Stockham strips.
#[inline]
#[must_use]
pub(crate) fn l2_strip_budget_bytes() -> usize {
    detect_l2_bytes()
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

/// Descending list of SIMD-vectorized strip widths supported on the active CPU (never emitting
/// unvectorized `w = 2` on `x86_64`).
#[inline]
#[must_use]
pub(crate) fn batch_strip_candidates() -> &'static [usize] {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() {
            return &[8, 4];
        }
        if x86_avx2::has_avx2_fma() {
            return &[4];
        }
        &[]
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() {
            return &[2];
        }
        &[]
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        &[]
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
        if x86_avx512::has_avx512()
            && (stage.l >= 8 || (stage.l == 1 && stage.radix == 8 && stage.m >= 8))
        {
            x86_avx512::stockham_stage_1d_avx512(stage, src_re, src_im, dst_re, dst_im);
            return;
        }
        if x86_avx2::has_avx2_fma()
            && (stage.l >= 4 || (stage.l == 1 && matches!(stage.radix, 2 | 4 | 8) && stage.m >= 4))
        {
            x86_avx2::stockham_stage_1d_avx2(stage, src_re, src_im, dst_re, dst_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon()
            && (stage.l >= 2 || (stage.l == 1 && matches!(stage.radix, 2 | 4 | 8) && stage.m >= 2))
        {
            aarch64_neon::stockham_stage_1d_neon(stage, src_re, src_im, dst_re, dst_im);
            return;
        }
    }
    stockham_stage_1d_scalar(stage, src_re, src_im, dst_re, dst_im);
}

/// Dispatch one strided `width`-column row-major Split-Complex Stockham stage across the best ISA.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Strided batched Stockham stage takes stage metadata, width, source/destination row strides, and split-complex planes."
)]
pub(crate) fn stockham_stage_batched_strided(
    stage: &StageTwiddles,
    width: usize,
    src_stride: usize,
    dst_stride: usize,
    src_re: &[f64],
    src_im: &[f64],
    dst_re: &mut [f64],
    dst_im: &mut [f64],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && width >= 8 {
            x86_avx512::stockham_stage_batched_strided_avx512(
                stage, width, src_stride, dst_stride, src_re, src_im, dst_re, dst_im,
            );
            return;
        }
        if x86_avx2::has_avx2_fma() && width >= 4 {
            x86_avx2::stockham_stage_batched_strided_avx2(
                stage, width, src_stride, dst_stride, src_re, src_im, dst_re, dst_im,
            );
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && width >= 2 {
            aarch64_neon::stockham_stage_batched_strided_neon(
                stage, width, src_stride, dst_stride, src_re, src_im, dst_re, dst_im,
            );
            return;
        }
    }
    stockham_stage_batched_range_scalar(
        stage, src_stride, dst_stride, 0, width, src_re, src_im, dst_re, dst_im,
    );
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
            x86_avx512_tile::transpose_split_avx512(
                src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
            );
            return;
        }
        if x86_avx2::has_avx2_fma() && nrows >= 4 && ncols >= 4 {
            x86_avx2_tile::transpose_split_avx2(
                src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
            );
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && nrows >= 2 && ncols >= 2 {
            aarch64_neon_tile::transpose_split_neon(
                src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
            );
            return;
        }
    }
    transpose_split_scalar(
        src_re, src_im, src_stride, dst_re, dst_im, dst_stride, nrows, ncols,
    );
}

/// Dispatch single-plane 8-column `ColMajor` gather into row-major `(n, 8)` AoSoA `dst`.
#[inline]
pub(crate) fn gather_cols_8(cols: [&[f64]; 8], dst: &mut [f64]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && cols[0].len() >= 8 {
            x86_avx512_tile::gather_cols_8_avx512(cols, dst);
            return;
        }
    }
    gather_cols_scalar(cols, dst);
}

/// Dispatch single-plane 8-column `ColMajor` scatter from row-major `(n, 8)` AoSoA `src` with
/// fused `alpha` scaling.
#[inline]
pub(crate) fn scatter_cols_8_scaled(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && cols[0].len() >= 8 {
            x86_avx512_tile::scatter_cols_8_scaled_avx512(src, alpha, cols);
            return;
        }
    }
    scatter_cols_scaled_scalar(src, alpha, cols);
}

/// Dispatch single-plane 4-column `ColMajor` gather into row-major `(n, 4)` AoSoA `dst`.
#[inline]
pub(crate) fn gather_cols_4(cols: [&[f64]; 4], dst: &mut [f64]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() && cols[0].len() >= 4 {
            x86_avx2_tile::gather_cols_4_avx2(cols, dst);
            return;
        }
    }
    gather_cols_scalar(cols, dst);
}

/// Dispatch single-plane 4-column `ColMajor` scatter from row-major `(n, 4)` AoSoA `src` with
/// fused `alpha` scaling.
#[inline]
pub(crate) fn scatter_cols_4_scaled(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 4]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() && cols[0].len() >= 4 {
            x86_avx2_tile::scatter_cols_4_scaled_avx2(src, alpha, cols);
            return;
        }
    }
    scatter_cols_scaled_scalar(src, alpha, cols);
}

/// Dispatch single-plane 2-column `ColMajor` gather into row-major `(n, 2)` AoSoA `dst`.
#[inline]
pub(crate) fn gather_cols_2(cols: [&[f64]; 2], dst: &mut [f64]) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && cols[0].len() >= 2 {
            aarch64_neon_tile::gather_cols_2_neon(cols, dst);
            return;
        }
    }
    gather_cols_scalar(cols, dst);
}

/// Dispatch single-plane 2-column `ColMajor` scatter from row-major `(n, 2)` AoSoA `src` with
/// fused `alpha` scaling.
#[inline]
pub(crate) fn scatter_cols_2_scaled(src: &[f64], alpha: f64, cols: &mut [&mut [f64]; 2]) {
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && cols[0].len() >= 2 {
            aarch64_neon_tile::scatter_cols_2_scaled_neon(src, alpha, cols);
            return;
        }
    }
    scatter_cols_scaled_scalar(src, alpha, cols);
}

/// Dispatch vectorized hardware-FMA Bailey Step-2 twiddle recurrence and modulation across
/// `nrows` rows of a `width`-column split-complex strip.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "Bailey step-2 twiddle recurrence updates cur_c/cur_s and modulates nrows rows of split-complex strip data."
)]
pub(crate) fn bailey_twiddle_step(
    width: usize,
    step_cos: &[f64],
    step_sin: &[f64],
    cur_c: &mut [f64],
    cur_s: &mut [f64],
    data_re: &mut [f64],
    data_im: &mut [f64],
    data_stride: usize,
    nrows: usize,
) {
    if nrows == 0 || width == 0 {
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512::has_avx512() && width >= 8 {
            x86_avx512_tile::bailey_twiddle_step_avx512(
                width,
                step_cos,
                step_sin,
                cur_c,
                cur_s,
                data_re,
                data_im,
                data_stride,
                nrows,
            );
            return;
        }
        if x86_avx2::has_avx2_fma() && width >= 4 {
            x86_avx2_tile::bailey_twiddle_step_avx2(
                width,
                step_cos,
                step_sin,
                cur_c,
                cur_s,
                data_re,
                data_im,
                data_stride,
                nrows,
            );
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && width >= 2 {
            aarch64_neon_tile::bailey_twiddle_step_neon(
                width,
                step_cos,
                step_sin,
                cur_c,
                cur_s,
                data_re,
                data_im,
                data_stride,
                nrows,
            );
            return;
        }
    }
    bailey_twiddle_step_scalar(
        width,
        step_cos,
        step_sin,
        cur_c,
        cur_s,
        data_re,
        data_im,
        data_stride,
        nrows,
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
            x86_avx512_tile::pointwise_mul_split_avx512(a_re, a_im, b_re, b_im, out_re, out_im);
            return;
        }
        if x86_avx2::has_avx2_fma() && n >= 4 {
            x86_avx2_tile::pointwise_mul_split_avx2(a_re, a_im, b_re, b_im, out_re, out_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && n >= 2 {
            aarch64_neon_tile::pointwise_mul_split_neon(a_re, a_im, b_re, b_im, out_re, out_im);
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
            x86_avx512_tile::scale_in_place_avx512(buf, alpha);
            return;
        }
        if x86_avx2::has_avx2_fma() && n >= 4 {
            x86_avx2_tile::scale_in_place_avx2(buf, alpha);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && n >= 2 {
            aarch64_neon_tile::scale_in_place_neon(buf, alpha);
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
            x86_avx512_tile::deinterleave_pairs_avx512(src, out_re, out_im);
            return;
        }
        if x86_avx2::has_avx2_fma() && h >= 4 {
            x86_avx2_tile::deinterleave_pairs_avx2(src, out_re, out_im);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && h >= 2 {
            aarch64_neon_tile::deinterleave_pairs_neon(src, out_re, out_im);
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
            x86_avx512_tile::interleave_pairs_scaled_avx512(in_re, in_im, beta, dst);
            return;
        }
        if x86_avx2::has_avx2_fma() && h >= 4 {
            x86_avx2_tile::interleave_pairs_scaled_avx2(in_re, in_im, beta, dst);
            return;
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_neon::has_neon() && h >= 2 {
            aarch64_neon_tile::interleave_pairs_scaled_neon(in_re, in_im, beta, dst);
            return;
        }
    }
    let _ = h;
    interleave_pairs_scaled_scalar(in_re, in_im, beta, dst);
}
