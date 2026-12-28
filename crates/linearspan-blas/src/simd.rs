//! Runtime SIMD dispatch seam for `linearspan-blas`.
//!
//! When the default `simd` feature is enabled:
//! - On `x86_64` hosts supporting AVX-512 (`avx512f + avx512dq + avx512vl + fma`), Level-1,
//!   Level-2, and Level-3 kernels dispatch above their portable ZMM crossovers to the AVX-512
//!   backend (`16 x 8` Level-3 BLIS, `Tree-16` reductions, checked vector ops, `8 x 8` tile
//!   transposes, and Level-2 `gemv`/`symv_lower`/`ger`), falling back seamlessly to AVX2+FMA.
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
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512_blas12;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512_direct;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86_avx512_eft;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon_blas12;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_neon_eft;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2::has_avx2_fma;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx512::has_avx512;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx512_direct::{
    try_trmm_lower_left_in_place_leaf_avx512, try_trmm_lower_left_leaf_avx512,
    try_trmm_lower_t_right_in_place_leaf_avx512, try_trmm_lower_t_right_leaf_avx512,
    try_trsm_left_update_avx512,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx512_eft::{
    try_axpy_short_avx2_fma as try_axpy_short_simd, try_checked_dd_add_lanes_avx512,
    try_trsm_lower_diag_avx512, try_trsm_upper_diag_avx512,
    try_xpby_short_avx2_fma as try_xpby_short_simd,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_gemm_fused_checked(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    if x86_avx512_direct::try_gemm_direct_checked_avx512(beta, c, alpha, a, b, par) {
        return true;
    }
    if x86_avx512::use_avx512_blas3(c.nrows(), c.ncols(), a.ncols(), false) {
        return x86_avx512::try_gemm_fused_checked_avx512(beta, c, alpha, a, b, par, ws);
    }
    if matches!(par, Par::Threads(t) if t > 1) {
        return false;
    }
    x86_avx2::try_gemm_fused_checked(beta, c, alpha, a, b, par, ws)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_gemmt_fused_checked<const LOWER: bool>(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    par: Par,
    ws: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    if x86_avx512::use_avx512_blas3(c.nrows(), c.nrows(), a.ncols(), true) {
        return x86_avx512::try_gemmt_fused_checked_avx512::<LOWER>(beta, c, alpha, a, b, par, ws);
    }
    x86_avx2::try_gemmt_fused_checked::<LOWER>(beta, c, alpha, a, b, par, ws)
}
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
macro_rules! stub_non_x86 {
    ($(fn $name:ident ($($arg:ty),*) -> $ret:ty = $val:expr;)*) => {
        $(#[inline] pub(crate) fn $name($(_: $arg),*) -> $ret { $val })*
    };
}
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
stub_non_x86! {
    fn has_avx2_fma() -> bool = false;
    fn has_avx512() -> bool = false;
    fn try_axpy_short_simd(f64, &[f64], &mut [f64]) -> bool = false;
    fn try_checked_dd_add_lanes_avx512(&mut [f64], &mut [f64], &[f64], u32) -> Option<bool> = None;
    fn try_xpby_short_simd(&[f64], f64, &mut [f64]) -> Option<bool> = None;
    fn try_trsm_left_update_avx512(&mut MatMut<'_, f64>, (usize, usize, usize, usize), MatRef<'_, f64>, Par, &mut Workspace) -> Result<bool> = Ok(false);
    fn try_trsm_lower_diag_avx512(MatRef<'_, f64>, bool, &mut MatMut<'_, f64>) -> usize = 0;
    fn try_trsm_upper_diag_avx512(MatRef<'_, f64>, &mut MatMut<'_, f64>) -> usize = 0;
    fn try_trmm_lower_left_leaf_avx512(bool, &mut MatMut<'_, f64>, MatRef<'_, f64>, MatRef<'_, f64>) -> bool = false;
    fn try_trmm_lower_left_in_place_leaf_avx512(MatRef<'_, f64>, &mut MatMut<'_, f64>) -> bool = false;
    fn try_trmm_lower_t_right_leaf_avx512(&mut MatMut<'_, f64>, MatRef<'_, f64>, MatRef<'_, f64>) -> bool = false;
    fn try_trmm_lower_t_right_in_place_leaf_avx512(MatRef<'_, f64>, &mut MatMut<'_, f64>) -> bool = false;
}
#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_gemmt_fused_checked<const LOWER: bool>(
    _: f64,
    _: &mut MatMut<'_, f64>,
    _: f64,
    _: MatRef<'_, f64>,
    _: MatRef<'_, f64>,
    _: Par,
    _: &mut dyn crate::blas3::PackingScratch,
) -> bool {
    false
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::{with_fma, with_fma as with_simd};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::with_fma;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx512_eft::with_simd;
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn with_fma<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline]
pub(crate) fn with_simd<R>(kernel: impl FnOnce() -> R) -> R {
    kernel()
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_blas12::{
    try_checked_gemv, try_gemv_avx2, try_ger_avx2, try_symv_lower_avx2,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx512_blas12::{try_gemv_avx512, try_ger_avx512, try_symv_lower_avx512};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_checked_stream(
    c: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    if x86_avx512::use_avx512_blas3(c.nrows(), c.ncols(), a.ncols(), false) {
        return false;
    }
    x86_avx2_direct::try_checked_stream(c, a, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_trsm_panel(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    if x86_avx512::has_avx512() {
        let done = x86_avx512::trsm_panel_avx512(l, b.reborrow_mut())?;
        if done != (0, 0) {
            return Ok(done);
        }
    }
    x86_avx2_direct::try_trsm_panel(l, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_eft::{
    try_axpy_mixed_avx2, try_commit_binary_mixed_avx2, try_compensated_gemv_avx2,
    try_dot2_4way_avx2, try_dot2_4way_parts_avx2, try_dot2_strided_avx2,
    try_dot2_weighted_4way_avx2, try_eval_sym_lower_window_eft_avx2,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_overwrite(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: Option<MatRef<'_, f64>>,
) -> bool {
    if let Some(b_mat) = b
        && alpha == 1.0
        && beta == 0.0
        && a.nrows().max(a.ncols()).max(c.ncols()) > x86_avx512_direct::L1D_UNPACKLESS_ZMM_FLOOR
        && x86_avx512_direct::try_gemm_direct_avx512::<true>(beta, c, alpha, a, b_mat, false)
    {
        return true;
    }
    x86_avx2_small::try_overwrite(beta, c, alpha, a, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) use x86_avx2_vec::{
    add_slices_dispatch, add_sub_in_place_dispatch,
    hadamard_slices_avx2 as hadamard_slices_dispatch, scale_slices_avx2 as scale_slices_dispatch,
    sub_slices_dispatch, try_dot_f32_avx2 as try_dot_f32_simd, try_fused_binary_alloc_avx2,
    xpby_slices_avx2 as xpby_slices_dispatch,
};
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_dot_block_16_simd(a: &[f64], b: &[f64]) -> Option<(f64, f64)> {
    if a.len().min(b.len()) >= x86_avx512_blas12::ZMM_BLAS1_F64_MIN
        && let Some(r) = x86_avx512_blas12::dot_block_16_avx512(a, b)
    {
        return Some(r);
    }
    x86_avx2_vec::dot_block_16_avx2(a, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_sum_block_16_simd(x: &[f64]) -> Option<f64> {
    if x.len() >= x86_avx512_blas12::ZMM_BLAS1_F64_MIN
        && let Some(r) = x86_avx512_blas12::sum_block_16_avx512(x)
    {
        return Some(r);
    }
    x86_avx2_vec::sum_block_16_avx2(x)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_asum_block_16_simd(x: &[f64]) -> Option<f64> {
    if x.len() >= x86_avx512_blas12::ZMM_BLAS1_F64_MIN
        && let Some(r) = x86_avx512_blas12::asum_block_16_avx512(x)
    {
        return Some(r);
    }
    x86_avx2_vec::asum_block_16_avx2(x)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_nrm2_block_16_simd(x: &[f64]) -> Option<(f64, u64)> {
    if x.len() >= x86_avx512_blas12::ZMM_BLAS1_F64_MIN
        && let Some(r) = x86_avx512_blas12::nrm2_block_16_avx512(x)
    {
        return Some(r);
    }
    x86_avx2_vec::nrm2_block_16_avx2(x)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_dot_f32_block_16_simd(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len().min(b.len()) >= x86_avx512_blas12::ZMM_BLAS1_F32_MIN
        && let Some(r) = x86_avx512_blas12::dot_f32_block_16_avx512(a, b)
    {
        return Some(r);
    }
    x86_avx2_vec::dot_f32_block_16_avx2(a, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_sum_f32_to_f64_block_16_simd(x: &[f32]) -> Option<f64> {
    if x.len() >= x86_avx512_blas12::ZMM_BLAS1_F32_MIN
        && let Some(r) = x86_avx512_blas12::sum_f32_to_f64_block_16_avx512(x)
    {
        return Some(r);
    }
    x86_avx2_vec::sum_f32_to_f64_block_16_avx2(x)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_slice_exp_lt_avx2(s: &[f64], exp_limit: u32) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_slice_exp_lt_avx512(s, exp_limit) {
        return Some(ok);
    }
    x86_avx2_vec::try_slice_exp_lt_avx2(s, exp_limit)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_slices_exp_lt2_avx2(a: &[f64], ea: u32, b: &[f64], eb: u32) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_slices_exp_lt2_avx512(a, ea, b, eb) {
        return Some(ok);
    }
    x86_avx2_vec::try_slices_exp_lt2_avx2(a, ea, b, eb)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_axpy_f32_to_f64_simd(alpha: f64, x: &[f32], y: &mut [f64]) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_axpy_f32_to_f64_avx512(alpha, x, y) {
        return Some(ok);
    }
    x86_avx2_vec::try_axpy_f32_to_f64_avx2(alpha, x, y)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_xpby_checked_simd(x: &[f64], beta: f64, y: &mut [f64]) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_xpby_checked_avx512(x, beta, y) {
        return Some(ok);
    }
    x86_avx2_vec::try_xpby_checked_avx2(x, beta, y)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_checked_binary_slices_simd<const SUB: bool>(
    dst: &mut [f64],
    a: &[f64],
    b: &[f64],
) -> Option<bool> {
    let zmm = if SUB {
        x86_avx512_blas12::try_sub_checked_avx512(dst, a, b)
    } else {
        x86_avx512_blas12::try_add_checked_avx512(dst, a, b)
    };
    if let Some(ok) = zmm {
        return Some(ok);
    }
    x86_avx2_vec::try_checked_binary_slices_avx2::<SUB>(dst, a, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_checked_binary_in_place_simd<const SUB: bool>(
    dst: &mut [f64],
    rhs: &[f64],
) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_checked_binary_in_place_avx512::<SUB>(dst, rhs) {
        return Some(ok);
    }
    x86_avx2_vec::try_checked_binary_in_place_avx2::<SUB>(dst, rhs)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_scale_checked_simd(dst: &mut [f64], alpha: f64, x: &[f64]) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_scale_checked_avx512(dst, alpha, x) {
        return Some(ok);
    }
    x86_avx2_vec::try_scale_checked_avx2(dst, alpha, x)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_hadamard_checked_simd(dst: &mut [f64], a: &[f64], b: &[f64]) -> Option<bool> {
    if let Some(ok) = x86_avx512_blas12::try_hadamard_checked_avx512(dst, a, b) {
        return Some(ok);
    }
    x86_avx2_vec::try_hadamard_checked_avx2(dst, a, b)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn widen_f32_slices_dispatch(src: &[f32], dst: &mut [f64]) {
    if x86_avx512_blas12::try_widen_f32_to_f64_avx512(src, dst) {
        return;
    }
    x86_avx2_vec::widen_f32_slices_avx2(src, dst);
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_argmax_abs_simd(x: &[f64]) -> Option<Result<Option<usize>>> {
    if let Some(res) = x86_avx512_blas12::try_argmax_abs_avx512(x) {
        return Some(res);
    }
    x86_avx2_vec::try_argmax_abs_avx2(x)
}
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn try_transpose_col_to_row_simd<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    nrows: usize,
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    if let Some(res) =
        x86_avx512_blas12::try_transpose_col_to_row_avx512(src_data, ld, nrows, ncols, dst, convert)
    {
        return Some(res);
    }
    x86_avx2_vec::try_transpose_col_to_row_avx2(src_data, ld, nrows, ncols, dst, convert)
}

#[inline]
pub(crate) fn try_dot2_16way_simd(a: &[f64], b: &[f64]) -> Option<(f64, f64)> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        x86_avx512_eft::try_dot2_16way_x86(a, b)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        aarch64_neon_eft::try_dot2_16way_neon(a, b)
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (a, b);
        None
    }
}

#[inline]
pub(crate) fn try_dd_add_lanes_simd(sum_hi: &mut [f64], sum_lo: &mut [f64], x: &[f64]) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512_eft::try_dd_add_lanes_avx512(sum_hi, sum_lo, x) {
            return true;
        }
        x86_avx2_eft::try_dd_add_avx2((sum_hi, sum_lo), None, x)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        aarch64_neon_eft::try_dd_add_lanes_neon(sum_hi, sum_lo, x)
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (sum_hi, sum_lo, x);
        false
    }
}

#[inline]
pub(crate) fn try_dd_add_sq_lanes_simd(
    sum_hi: &mut [f64],
    sum_lo: &mut [f64],
    sq_hi: &mut [f64],
    sq_lo: &mut [f64],
    x: &[f64],
) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx512_eft::try_dd_add_sq_lanes_avx512(sum_hi, sum_lo, sq_hi, sq_lo, x) {
            return true;
        }
        x86_avx2_eft::try_dd_add_avx2((sum_hi, sum_lo), Some((sq_hi, sq_lo)), x)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        aarch64_neon_eft::try_dd_add_sq_lanes_neon(sum_hi, sum_lo, sq_hi, sq_lo, x)
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (sum_hi, sum_lo, sq_hi, sq_lo, x);
        false
    }
}

#[inline]
pub(crate) fn try_pack_row_major_to_stb_simd<const B: usize>(
    src: &[f64],
    nrows: usize,
    row_stride: usize,
    c0: usize,
    b_len: usize,
    pad_bits: u64,
    dst_tile: &mut [f64],
) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let dims = (nrows, row_stride, c0, b_len);
        if x86_avx512_eft::try_pack_row_major_to_stb_avx512::<B>(src, dims, dst_tile) {
            return true;
        }
        x86_avx2_vec::try_stb_avx2::<B, true>(src, dst_tile, dims, pad_bits)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        aarch64_neon::try_pack_row_major_to_stb_neon::<B>(
            src, nrows, row_stride, c0, b_len, pad_bits, dst_tile,
        )
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (src, nrows, row_stride, c0, b_len, pad_bits, dst_tile);
        false
    }
}

#[inline]
pub(crate) fn try_unpack_stb_to_row_major_simd<const B: usize>(
    src_tile: &[f64],
    nrows: usize,
    dst: &mut [f64],
    row_stride: usize,
    c0: usize,
    b_len: usize,
) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let dims = (nrows, row_stride, c0, b_len);
        if x86_avx512_eft::try_unpack_stb_to_row_major_avx512::<B>(src_tile, dst, dims) {
            return true;
        }
        x86_avx2_vec::try_stb_avx2::<B, false>(src_tile, dst, dims, 0)
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        aarch64_neon::try_unpack_stb_to_row_major_neon::<B>(
            src_tile, nrows, dst, row_stride, c0, b_len,
        )
    }
    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let _ = (src_tile, nrows, dst, row_stride, c0, b_len);
        false
    }
}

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

use linearspan_core::{Error, Float, MatMut, MatRef, Par, Result, Workspace, WorkspaceFrame};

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

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_dot_block_16_simd(_: &[f64], _: &[f64]) -> Option<(f64, f64)> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_sum_block_16_simd(_: &[f64]) -> Option<f64> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_asum_block_16_simd(_: &[f64]) -> Option<f64> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_nrm2_block_16_simd(_: &[f64]) -> Option<(f64, u64)> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_sum_f32_to_f64_block_16_simd(_: &[f32]) -> Option<f64> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_dot_f32_block_16_simd(_: &[f32], _: &[f32]) -> Option<f64> {
    None
}

#[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
#[inline]
pub(crate) fn try_axpy_f32_to_f64_simd(_: f64, _: &[f32], _: &mut [f64]) -> Option<bool> {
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
pub(crate) fn try_transpose_col_to_row_simd<T: Float, U: Float>(
    _: &[T],
    _: usize,
    _: usize,
    _: usize,
    _: &mut MatMut<'_, U>,
    _: impl Fn(T) -> U + Copy,
) -> Option<Result<()>> {
    None
}

#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
macro_rules! impl_xpose_strip {
    ($name:ident, $feat:literal, $src_ty:ty, $dst_ty:ty, $kernel:ident, $conv:path) => {
        #[inline]
        #[target_feature(enable = $feat)]
        fn $name<const H: usize>(
            src_base: &[$src_ty],
            ld: usize,
            ncols: usize,
            rows: [&mut [$dst_ty]; H],
        ) {
            let mut d = rows.map(|row| row.as_chunks_mut::<4>());
            let nblk = ncols / 4;
            let body = nblk * 4;
            {
                let (d_groups, _) = d.as_chunks_mut::<4>();
                for blk in 0..nblk {
                    let base = blk * 4 * ld;
                    let (s0, _) = src_base[base..base + H].as_chunks::<4>();
                    let (s1, _) = src_base[base + ld..base + ld + H].as_chunks::<4>();
                    let (s2, _) = src_base[base + 2 * ld..base + 2 * ld + H].as_chunks::<4>();
                    let (s3, _) = src_base[base + 3 * ld..base + 3 * ld + H].as_chunks::<4>();
                    for (b, [g0, g1, g2, g3]) in d_groups.iter_mut().enumerate() {
                        $kernel(
                            [&s0[b], &s1[b], &s2[b], &s3[b]],
                            [
                                &mut g0.0[blk],
                                &mut g1.0[blk],
                                &mut g2.0[blk],
                                &mut g3.0[blk],
                            ],
                        );
                    }
                }
            }
            for (t, c) in (body..ncols).enumerate() {
                let col = &src_base[c * ld..c * ld + H];
                for (slot, &val) in d.iter_mut().zip(col.iter()) {
                    slot.1[t] = $conv(val);
                }
            }
        }
    };
}
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) use impl_xpose_strip;

macro_rules! run_tile_strips {
    ($src_data:expr, $ld:expr, $nrows:expr, $ncols:expr, $dst:expr, $u_ty:ty, $cb:ident, $($extra:expr),*) => {{
        let cap = $crate::simd::tile_strip_cap::<$u_ty>($dst.row_stride());
        let col_step = if $ncols <= 128 { $ncols } else { 128 };
        let mut start = 0_usize;
        while start < $ncols {
            let blk_cols = ($ncols - start).min(col_step);
            let src_panel = &$src_data[start * $ld..];
            let mut r = 0_usize;
            if cap >= 16 {
                while r + 16 <= $nrows {
                    let (mut top, mut bot) = $dst
                        .reborrow_mut()
                        .subrows_mut(r, 16)?
                        .split_at_row_mut(8)?;
                    let [t0, t1, t2, t3, t4, t5, t6, t7] = top
                        .row_slices_8_mut(0, start, blk_cols)
                        .ok_or_else($crate::simd::err_tile_row_span)?;
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = bot
                        .row_slices_8_mut(0, start, blk_cols)
                        .ok_or_else($crate::simd::err_tile_row_span)?;
                    $cb(
                        $($extra,)*
                        &src_panel[r..],
                        $ld,
                        blk_cols,
                        [
                            t0, t1, t2, t3, t4, t5, t6, t7, b0, b1, b2, b3, b4, b5, b6, b7,
                        ],
                    );
                    r += 16;
                }
            }
            if cap >= 8 {
                while r + 8 <= $nrows {
                    let rows = $dst
                        .row_slices_8_mut(r, start, blk_cols)
                        .ok_or_else($crate::simd::err_tile_row_span)?;
                    $cb($($extra,)* &src_panel[r..], $ld, blk_cols, rows);
                    r += 8;
                }
            }
            while r + 4 <= $nrows {
                let rows = $dst
                    .row_slices_4_mut(r, start, blk_cols)
                    .ok_or_else($crate::simd::err_tile_row_span)?;
                $cb($($extra,)* &src_panel[r..], $ld, blk_cols, rows);
                r += 4;
            }
            start += blk_cols;
        }
    }};
}
pub(crate) use run_tile_strips;

#[cold]
#[inline(never)]
pub(crate) fn err_tile_row_span() -> Error {
    Error::InvalidInput {
        detail: "invalid tile row span".into(),
    }
}

/// Choose the maximum row-strip height (`4`, `8`, or `16`) for column-to-row tile transposes
/// so destination rows never exceed 4 ways in any 64-set L1d cache set even when `dst` itself
/// has a power-of-two row stride (`2048B`, `4096B`, `65536` elements, etc.).
#[inline]
pub(crate) fn tile_strip_cap<U: Float>(dst_row_stride: usize) -> usize {
    let rs_bytes = dst_row_stride.saturating_mul(core::mem::size_of::<U>());
    if rs_bytes >= 4096 && (rs_bytes & 4095) == 0 {
        4
    } else if rs_bytes >= 2048 && (rs_bytes & 2047) == 0 {
        8
    } else {
        16
    }
}

/// Classify supported SIMD micro-tile transpose `(T, U)` pairs at monomorphization time:
/// `0` = `(f64 -> f64)`, `1` = `(f32 -> f32)`, `2` = `(f32 -> f64)`.
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
pub(crate) fn tile_transpose_kind<T: Float, U: Float>() -> Option<u8> {
    use core::any::TypeId;
    if TypeId::of::<T>() == TypeId::of::<f64>() && TypeId::of::<U>() == TypeId::of::<f64>() {
        Some(0)
    } else if TypeId::of::<T>() == TypeId::of::<f32>() && TypeId::of::<U>() == TypeId::of::<f32>() {
        Some(1)
    } else if TypeId::of::<T>() == TypeId::of::<f32>() && TypeId::of::<U>() == TypeId::of::<f64>() {
        Some(2)
    } else {
        None
    }
}

/// Copy `rem` (`1..=3`) trailing rows starting at `r0` in column-outer order so all `rem`
/// contiguous source elements in each column are consumed from a single cache line (avoiding
/// L1d set thrashing at power-of-two `ld` and per-element 2D bounds checks).
#[inline]
pub(crate) fn copy_rem_rows<T: Float, U: Float>(
    src_data: &[T],
    ld: usize,
    (r0, rem): (usize, usize),
    ncols: usize,
    dst: &mut MatMut<'_, U>,
    convert: impl Fn(T) -> U + Copy,
) -> Result<()> {
    let src_base = &src_data[r0..];
    match rem {
        1 => {
            let d0 = dst
                .row_slice_mut(r0, 0, ncols)
                .ok_or_else(err_tile_row_span)?;
            for (c, slot) in d0.iter_mut().enumerate() {
                *slot = convert(src_base[c * ld]);
            }
        }
        2 => {
            let (mut a, mut b) = dst.reborrow_mut().subrows_mut(r0, 2)?.split_at_row_mut(1)?;
            let d0 = a.row_slice_mut(0, 0, ncols).ok_or_else(err_tile_row_span)?;
            let d1 = b.row_slice_mut(0, 0, ncols).ok_or_else(err_tile_row_span)?;
            for (c, (x0, x1)) in d0.iter_mut().zip(d1.iter_mut()).enumerate() {
                let col = &src_base[c * ld..c * ld + 2];
                *x0 = convert(col[0]);
                *x1 = convert(col[1]);
            }
        }
        3 => {
            let (mut a, rest) = dst.reborrow_mut().subrows_mut(r0, 3)?.split_at_row_mut(1)?;
            let (mut b, mut g) = rest.split_at_row_mut(1)?;
            let d0 = a.row_slice_mut(0, 0, ncols).ok_or_else(err_tile_row_span)?;
            let d1 = b.row_slice_mut(0, 0, ncols).ok_or_else(err_tile_row_span)?;
            let d2 = g.row_slice_mut(0, 0, ncols).ok_or_else(err_tile_row_span)?;
            for (c, ((x0, x1), x2)) in d0
                .iter_mut()
                .zip(d1.iter_mut())
                .zip(d2.iter_mut())
                .enumerate()
            {
                let col = &src_base[c * ld..c * ld + 3];
                *x0 = convert(col[0]);
                *x1 = convert(col[1]);
                *x2 = convert(col[2]);
            }
        }
        _ => {}
    }
    Ok(())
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

#[inline]
pub(crate) fn try_ordinary_slice(s: &[f64]) -> Option<bool> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(ok) = x86_avx512_blas12::try_ordinary_slice_avx512(s) {
        return Some(ok);
    }
    let _ = s;
    None
}

/// A positive result certifies finite active entries (`PRODUCTS = false`) or ordinary-range
/// active entries (`PRODUCTS = true`). An unsupported layout or CPU falls through cleanly.
#[inline]
pub(crate) fn scan_fast_path<const PRODUCTS: bool>(a: MatRef<'_, f64>, lower: bool) -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if a.nrows().saturating_mul(a.ncols()) >= 64 {
        if lower
            && PRODUCTS
            && let Some(ok) = x86_avx512_blas12::try_ordinary_lower_tri_avx512(a)
        {
            return ok;
        }
        if !lower
            && let Some(flat) = a
                .try_as_col_major_slice()
                .or_else(|| a.try_as_row_major_slice())
            && let Some(ok) = if PRODUCTS {
                x86_avx512_blas12::try_ordinary_slice_avx512(flat)
            } else {
                x86_avx512_blas12::try_all_finite_avx512(flat)
            }
        {
            return ok;
        }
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
        let base = count * packing::blis_single_slab_scratch_elems(m, n, k);
        #[cfg(target_arch = "x86_64")]
        if x86_avx512::has_avx512() {
            return base.max(x86_avx512::avx512_scratch_elems(m, n, k, par, symmetric));
        }
        base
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
    let mut c = c;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if x86_avx512_direct::try_gemm_direct_unchecked_avx512(beta, &mut c, alpha, a, b, par) {
        return Ok(());
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if x86_avx512::use_avx512_blas3(c.nrows(), c.ncols(), a.ncols(), false) {
        return x86_avx512::gemm_avx512(beta, c, alpha, a, b, par, ws);
    }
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
        x86_avx2::has_avx2_fma() || x86_avx512::has_avx512()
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
    if x86_avx512::use_avx512_blas3(c.nrows(), c.nrows(), a.ncols(), true) {
        return x86_avx512::gemmt_avx512_with_frame::<LOWER>(beta, c, alpha, a, b, par, frame);
    }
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
    let mut c = c;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if x86_avx512_direct::try_gemm_direct_unchecked_avx512(beta, &mut c, alpha, a, b, par) {
        return Ok(());
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if x86_avx512::use_avx512_blas3(c.nrows(), c.ncols(), a.ncols(), false) {
        let need = x86_avx512::avx512_scratch_elems(c.nrows(), c.ncols(), a.ncols(), par, false)
            .saturating_mul(core::mem::size_of::<f64>());
        if frame.remaining_bytes() >= need {
            let mut frame = frame;
            return x86_avx512::gemm_avx512(beta, c, alpha, a, b, par, &mut frame);
        }
        if beta == 0.0
            && alpha == 1.0
            && matches!(par, Par::Seq | Par::Threads(0 | 1))
            && x86_avx2_direct::try_checked_stream(&mut c, a, b)
        {
            return Ok(());
        }
    }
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

/// Upper bound (in `f64` elements) on scratch required by direct sample-partitioned Gram
/// (`GramAvx2::try_gram`) for any subproblem with `n' <= n` features and `k' <= k` samples.
#[inline]
#[must_use]
pub(crate) fn gram_direct_scratch_elems(n: usize, k: usize, par: Par) -> usize {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if x86_avx2::has_avx2_fma() {
            return x86_avx2_direct::GramAvx2::scratch_elems(n, k, par);
        }
    }
    let _ = (n, k, par);
    0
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
    ws: &mut dyn crate::blas3::PackingScratch,
) -> Result<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let mut c = c;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if beta == 0.0
            && alpha == 1.0
            && let Some(gram) = x86_avx2_direct::GramAvx2::detect()
            && gram.try_gram(c.reborrow_mut(), a, None, par, ws)?
        {
            return Ok(());
        }
        if x86_avx512::use_avx512_blas3(c.nrows(), c.nrows(), a.ncols(), true) {
            return x86_avx512::syrk_avx512(beta, c, alpha, a, true, par, ws);
        }
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::syrk_avx2(beta, c, alpha, a, par, ws);
        }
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
    let mut out = out;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if let Some(gram) = x86_avx2_direct::GramAvx2::detect()
            && gram.try_gram(out.reborrow_mut(), x.transpose(), Some(weights), par, ws)?
        {
            return Ok(());
        }
        if x86_avx512::use_avx512_blas3(out.nrows(), out.nrows(), x.nrows(), true) {
            return x86_avx512::gram_xtwx_avx512(out, x, weights, par, ws);
        }
        if x86_avx2::has_avx2_fma() {
            return x86_avx2::gram_xtwx_avx2(out, x, weights, par, ws);
        }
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
#[inline]
pub(crate) fn axpy_dispatch(alpha: f64, x: &[f64], y: &mut [f64]) {
    if x86_avx512_blas12::try_axpy_avx512(alpha, x, y) {
        return;
    }
    x86_avx2_blas12::axpy_avx2(alpha, x, y);
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) use aarch64_neon_blas12::scal_neon as scal_dispatch;
#[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(crate) use scal_scalar_4way as scal_dispatch;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
pub(crate) fn scal_dispatch(alpha: f64, x: &mut [f64]) {
    if x86_avx512_blas12::try_scal_avx512(alpha, x) {
        return;
    }
    x86_avx2_blas12::scal_avx2(alpha, x);
}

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
    if x86_avx512::use_avx512_blas3(c.nrows(), c.nrows(), a.ncols(), true) {
        return x86_avx512::syrk_avx512(beta, c, alpha, a, false, par, ws);
    }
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
    if x86_avx512::use_avx512_blas3(c.nrows(), c.nrows(), a.ncols(), true) {
        return x86_avx512::syr2k_lower_avx512(beta, c, alpha, a, b, par, ws);
    }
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
