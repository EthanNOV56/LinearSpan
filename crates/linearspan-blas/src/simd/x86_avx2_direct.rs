//! Direct GEMM/SYRK kernels, direct Gram and weighted Gram reductions,
//! and vector loads and stores shared with packed tiles. Gram dispatch checks
//! AVX2+FMA at runtime before distributing disjoint output slices to workers.
#![allow(
    unsafe_code,
    reason = "CPUID for tile selection, runtime-checked AVX2+FMA kernels, cache hints and unaligned loads and stores on fixed-size array references."
)]
use super::packing::{KC, MR, NR};
use linearspan_core::{MatMut, MatRef, Par, Workspace};
use std::arch::x86_64::{
    __m128d, __m256d, _mm_fmadd_pd, _mm_loadu_pd, _mm_mul_pd, _mm_set1_pd, _mm_setzero_pd,
    _mm_storeu_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
    _mm256_setzero_pd, _mm256_storeu_pd,
};

/// Hybrid x86 processors can trade broadcast throughput against panel traffic differently.
/// Query the worker's core type as a scheduling hint only. Both shapes use identical FMAs.
#[inline]
pub(super) fn prefer_tall_tile() -> bool {
    if cfg!(any(miri, target_env = "sgx")) {
        return false;
    }
    #[allow(unused_unsafe, reason = "__cpuid is unsafe on the 1.88 MSRV")]
    // SAFETY: x86_64 supports CPUID and we exclude SGX and Miri above.
    // Only registers are involved, so there are no memory preconditions.
    let leaf = |id| unsafe { std::arch::x86_64::__cpuid(id) };
    static HYBRID: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let supported = *HYBRID.get_or_init(|| {
        let info = leaf(0);
        // Require an advertised hybrid leaf on an Intel processor.
        info.eax >= 0x1a
            && info.ebx.to_le_bytes() == *b"Genu"
            && info.edx.to_le_bytes() == *b"ineI"
            && info.ecx.to_le_bytes() == *b"ntel"
            && leaf(7).edx & (1 << 15) != 0
    });
    // CPUID.1AH core type 20H identifies Intel Atom cores.
    supported && leaf(0x1a).eax >> 24 == 0x20
}

/// Prefetch a full six-column GEMM tile before reloading its previous KC sum.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn prefetch_tile(out: &[[f64; MR]], stride: usize, i: usize, enabled: bool) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    if !enabled {
        return;
    }
    for j in 0..NR {
        let row = &out[j * stride + i];
        #[allow(unused_unsafe, reason = "_mm_prefetch is unsafe on Rust 1.88")]
        // SAFETY: Indexing above selects a live, initialized [f64; MR] in
        // one of the six columns. This read hint takes a shared pointer,
        // requires no alignment and cannot write. AVX2 includes SSE.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().cast())
        }
    }
}

/// Unaligned 256-bit load of `4` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn loadu_pd4(src: &[f64; 4]) -> __m256d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 4]` (32 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 32 bytes, and `_mm256_loadu_pd` imposes no
    // 32-byte alignment requirement; `avx2` is enabled by this function's `#[target_feature]`.
    unsafe { _mm256_loadu_pd(ptr) }
}

/// Unaligned 256-bit store of `4` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn storeu_pd4(dst: &mut [f64; 4], vals: __m256d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 4]` (32 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 32 bytes, and
    // `_mm256_storeu_pd` imposes no 32-byte alignment requirement; `avx2` is enabled.
    unsafe { _mm256_storeu_pd(ptr, vals) }
}

/// Unaligned 128-bit load of `2` contiguous `f64` values from a safe fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn loadu_pd2(src: &[f64; 2]) -> __m128d {
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live shared reference to `[f64; 2]` (16 initialized bytes), so `ptr`
    // is non-null, carries valid provenance for 16 bytes, and `_mm_loadu_pd` imposes no 16-byte
    // alignment requirement; SSE2/AVX2 are enabled by `#[target_feature]`.
    unsafe { _mm_loadu_pd(ptr) }
}

/// Unaligned 128-bit store of `2` contiguous `f64` values into an exclusive fixed-size reference.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn storeu_pd2(dst: &mut [f64; 2], vals: __m128d) {
    let ptr = dst.as_mut_ptr();
    // SAFETY: `dst` is an exclusive mutable reference to `[f64; 2]` (16 writable bytes), so
    // `ptr` is non-null, unaliased, carries valid mutable provenance for 16 bytes, and
    // `_mm_storeu_pd` imposes no 16-byte alignment requirement; SSE2/AVX2 are enabled.
    unsafe { _mm_storeu_pd(ptr, vals) }
}

/// Vectorized column-major writeback of `8` contiguous rows `(top, bot)` into `col_slice`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn commit_col8_avx2(
    col_slice: &mut [f64],
    top: __m256d,
    bot: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
    first_k: bool,
) {
    let (chunks, _) = col_slice[..MR].as_chunks_mut::<4>();
    if first_k && beta == 0.0 {
        storeu_pd4(&mut chunks[0], _mm256_mul_pd(alpha_v, top));
        storeu_pd4(&mut chunks[1], _mm256_mul_pd(alpha_v, bot));
    } else if first_k && beta != 1.0 {
        let old0 = loadu_pd4(&chunks[0]);
        let old1 = loadu_pd4(&chunks[1]);
        storeu_pd4(
            &mut chunks[0],
            _mm256_fmadd_pd(alpha_v, top, _mm256_mul_pd(beta_v, old0)),
        );
        storeu_pd4(
            &mut chunks[1],
            _mm256_fmadd_pd(alpha_v, bot, _mm256_mul_pd(beta_v, old1)),
        );
    } else {
        let old0 = loadu_pd4(&chunks[0]);
        let old1 = loadu_pd4(&chunks[1]);
        storeu_pd4(&mut chunks[0], _mm256_fmadd_pd(alpha_v, top, old0));
        storeu_pd4(&mut chunks[1], _mm256_fmadd_pd(alpha_v, bot, old1));
    }
}

/// Vectorized column-major writeback of `4` contiguous rows into `col_slice[..4]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_col4_avx2(
    col_slice: &mut [f64],
    vals: __m256d,
    alpha_v: __m256d,
    beta_v: __m256d,
    beta: f64,
) {
    let (chunks, _) = col_slice[..4].as_chunks_mut::<4>();
    if beta == 0.0 {
        storeu_pd4(&mut chunks[0], _mm256_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd4(&chunks[0]);
        storeu_pd4(&mut chunks[0], _mm256_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd4(&chunks[0]);
        storeu_pd4(
            &mut chunks[0],
            _mm256_fmadd_pd(alpha_v, vals, _mm256_mul_pd(beta_v, old)),
        );
    }
}

/// Vectorized column-major writeback of `2` contiguous rows into `col_slice[..2]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn commit_col2_avx2(
    col_slice: &mut [f64],
    vals: __m128d,
    alpha_v: __m128d,
    beta_v: __m128d,
    beta: f64,
) {
    let (chunks, _) = col_slice[..2].as_chunks_mut::<2>();
    if beta == 0.0 {
        storeu_pd2(&mut chunks[0], _mm_mul_pd(alpha_v, vals));
    } else if beta == 1.0 {
        let old = loadu_pd2(&chunks[0]);
        storeu_pd2(&mut chunks[0], _mm_fmadd_pd(alpha_v, vals, old));
    } else {
        let old = loadu_pd2(&chunks[0]);
        storeu_pd2(
            &mut chunks[0],
            _mm_fmadd_pd(alpha_v, vals, _mm_mul_pd(beta_v, old)),
        );
    }
}

/// Scalar single-element FMA commit matching `blas3::gemm::commit_entry` bit-for-bit.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn commit_scalar_entry(slot: &mut f64, val: f64, alpha: f64, beta: f64, first_k: bool) {
    if first_k && beta == 0.0 {
        *slot = alpha * val;
    } else if first_k && beta != 1.0 {
        *slot = alpha.mul_add(val, beta * *slot);
    } else {
        *slot = alpha.mul_add(val, *slot);
    }
}

/// A slice spanning just the active rows of one column. All columns of the same
/// matrix have the same span, including for the strided right operand of SYRK.
#[inline(always)]
fn rhs_col(b: MatRef<'_, f64>, col: usize) -> &[f64] {
    let base = col * b.col_stride();
    let len = (b.nrows() - 1) * b.row_stride() + 1;
    &b.as_storage_slice()[base..base + len]
}

/// One outer product on eight independent FMA chains. The two B broadcasts
/// alternate, leaving room for eight accumulators and two contiguous A vectors.
macro_rules! rank1_update_8x4 {
    ($acc:ident, $a:expr, $b0:expr, $b1:expr, $b2:expr, $b3:expr) => {{
        let (ac, _) = $a.as_chunks::<4>();
        let a0 = loadu_pd4(&ac[0]);
        let a1 = loadu_pd4(&ac[1]);
        let v0 = _mm256_set1_pd($b0);
        let v1 = _mm256_set1_pd($b1);
        $acc[0][0] = _mm256_fmadd_pd(a0, v0, $acc[0][0]);
        $acc[0][1] = _mm256_fmadd_pd(a1, v0, $acc[0][1]);
        let v2 = _mm256_set1_pd($b2);
        $acc[1][0] = _mm256_fmadd_pd(a0, v1, $acc[1][0]);
        $acc[1][1] = _mm256_fmadd_pd(a1, v1, $acc[1][1]);
        let v3 = _mm256_set1_pd($b3);
        $acc[2][0] = _mm256_fmadd_pd(a0, v2, $acc[2][0]);
        $acc[2][1] = _mm256_fmadd_pd(a1, v2, $acc[2][1]);
        $acc[3][0] = _mm256_fmadd_pd(a0, v3, $acc[3][0]);
        $acc[3][1] = _mm256_fmadd_pd(a1, v3, $acc[3][1]);
    }};
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_col8(out: &mut [f64; MR], acc: [__m256d; 2]) {
    let (chunks, _) = out.as_chunks_mut::<4>();
    storeu_pd4(&mut chunks[0], acc[0]);
    storeu_pd4(&mut chunks[1], acc[1]);
}

/// Single-KC serial overwrite, after the common shape and coefficient checks.
/// Unsupported layouts and nonfinite sums fall back to the usual validators.
#[inline(never)]
pub(crate) fn try_checked_stream(
    c: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    use super::packing::MC;
    let (left, right) = if c.is_row_major() {
        (b.transpose(), a.transpose())
    } else {
        (a, b)
    };
    let (m, n, k) = (left.nrows(), right.ncols(), left.ncols());
    let (min_dim, min_depth) = if cfg!(miri) { (17, 9) } else { (48, 96) };
    if m.min(n) < min_dim
        || m > 2 * MC
        || n > 2 * MC
        || !(min_depth..=KC).contains(&k)
        || !m.is_multiple_of(16)
        || n / NR < m / MR
        || !super::x86_avx2::has_avx2_fma()
    {
        return false;
    }
    let out = if c.is_row_major() {
        c.try_as_row_major_slice_mut()
    } else {
        c.try_as_col_major_slice_mut()
    };
    let (Some(c), Some(a), Some(b)) = (
        out,
        left.try_as_col_major_slice(),
        right.try_as_col_major_slice(),
    ) else {
        return false;
    };
    // The ordinary path can pack a misaligned left panel. Keep the
    // scratch-free stream on every core in that case, so migrating
    // cannot turn a successful fixed-frame call into a capacity error.
    if a.as_ptr().addr().is_multiple_of(32) && prefer_tall_tile() {
        return false;
    }
    // SAFETY: AVX2 and FMA are present. Both compact inputs are shared,
    // C is exclusive and disjoint. Slice indexing checks every access,
    // vector loads and stores support unaligned arrays, and the bounds
    // above cap the staging buffer and cover every input row and column.
    unsafe { super::stream::checked_stream(c, a, b, m, n, k) }
}

/// Try a complete overwrite before the generic strided dispatch. A failure
/// leaves C untouched so the public validator can report the original name
/// and column-major index, including for row-major views.
#[inline(always)]
pub(crate) fn try_overwrite(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: Option<MatRef<'_, f64>>,
) -> bool {
    use super::packing::{DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX};
    let (m, k) = a.shape();
    let n = c.ncols();
    // These limits bound every factor's logical byte count. Beta zero
    // makes C inactive, so only A and (for GEMM) B must be checked.
    if alpha != 1.0
        || beta != 0.0
        || !(1..=DIRECT_SMALL_DIM_MAX).contains(&m)
        || !(1..=DIRECT_SMALL_DIM_MAX).contains(&n)
        || k == 0
        || c.nrows() != m
        || !super::x86_avx2::has_avx2_fma()
    {
        return false;
    }
    // The longer overwrite is only for complete symmetric products with
    // short, disjoint rows of X = Aᵀ. Stop below two parallel SYRK slabs.
    // With m in 1..=32 the triangular work bound also bounds the input bytes.
    // gram_xtx_into enters here only at depths >= 256. It must never
    // select the finiteness-only compact check.
    const {
        assert!(DIRECT_SMALL_K_MAX < 256);
    }
    let panels = k > DIRECT_SMALL_K_MAX;
    if panels
        && (b.is_some()
            || m < MR
            || k.saturating_mul(m * (m + 1) / 2) >= 2 * super::packing::SYRK_SLAB_FMAS
            || !matches!(a.row_stride(), 1 | 2)
            || a.col_stride() <= (m - 1) * a.row_stride())
    {
        return false;
    }
    // Row-major GEMM stores Cᵀ = Bᵀ Aᵀ. Each FMA still visits p in order.
    if let Some(b) = b {
        if b.shape() != (k, n) {
            return false;
        }
        let (dst, left, right, rows, cols) = if c.row_stride() == 1 {
            (
                c.try_as_col_major_slice_mut(),
                a.try_as_col_major_slice(),
                b.try_as_col_major_slice(),
                m,
                n,
            )
        } else {
            (
                c.try_as_row_major_slice_mut(),
                b.try_as_row_major_slice(),
                a.try_as_row_major_slice(),
                n,
                m,
            )
        };
        if ((rows == 4 && cols.is_multiple_of(4)) || rows.is_multiple_of(MR))
            && let (Some(dst), Some(left), Some(right)) = (dst, left, right)
        {
            // SAFETY: AVX2+FMA were detected. Both inputs are shared, dst
            // is exclusive and disjoint. All accesses are checked and unaligned.
            return unsafe { checked_product(dst, left, right, rows, cols, k) };
        }
        return false;
    }
    if m != n || !(panels || m == 4 || m.is_multiple_of(MR)) {
        return false;
    }
    // C is bitwise symmetric, so its storage can use either order.
    let dst = if c.row_stride() == 1 {
        c.try_as_col_major_slice_mut()
    } else {
        c.try_as_row_major_slice_mut()
    };
    let Some(dst) = dst else {
        return false;
    };
    if panels || a.try_as_col_major_slice().is_some() {
        // SAFETY: AVX2+FMA were detected. The input slice is shared, dst
        // is exclusive and disjoint. All accesses are checked and unaligned.
        return unsafe { checked_symmetric(dst, a, panels) };
    }
    if let Some(left) = a.try_as_row_major_slice() {
        // SAFETY: AVX2+FMA were detected. Shared input, disjoint exclusive
        // output and private stack storage use checked, unaligned accesses.
        return unsafe { checked_symmetric_row(dst, left, m, k) };
    }
    false
}

#[target_feature(enable = "avx2,fma")]
fn checked_product(c: &mut [f64], a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> bool {
    if m == 4 {
        if !super::x86_avx2_blas12::finite_strips([a, b]) {
            return false;
        }
        overwrite_four(c, a, Some(b));
        return true;
    }
    // Leave only full groups after the leading strip. Eight rows use
    // four columns at a time. Taller kernels accept any even width.
    match m / MR {
        1 => match n % 4 {
            1 => checked_strip::<1, 1, 1>(c, a, b, k),
            2 => checked_strip::<1, 1, 2>(c, a, b, k),
            3 => checked_strip::<1, 1, 3>(c, a, b, k),
            _ => checked_strip::<1, 1, 4>(c, a, b, k),
        },
        2 => check_pairs::<2, 2>(c, a, b, n, k),
        3 => check_pairs::<3, 3>(c, a, b, n, k),
        4 => check_pairs::<4, 2>(c, a, b, n, k),
        _ => false,
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn check_pairs<const R: usize, const H: usize>(
    c: &mut [f64],
    a: &[f64],
    b: &[f64],
    n: usize,
    k: usize,
) -> bool {
    // The 16-row and 32-row kernels can handle any even width directly.
    // At depth one or two the first pair is at least as large as A.
    if R != 3 && k <= 2 && n.is_multiple_of(2) {
        if !super::x86_avx2_blas12::finite_strips([a, b]) {
            return false;
        }
        let left = a.as_chunks::<MR>().0;
        let out = c.as_chunks_mut::<MR>().0;
        overwrite_pairs::<R>(out, left, b, k);
        return true;
    }
    if n.is_multiple_of(2) {
        checked_strip::<R, H, 2>(c, a, b, k)
    } else {
        checked_strip::<R, H, 1>(c, a, b, k)
    }
}

/// Cover every row of A and the first W columns of B in one output strip.
/// A nonfinite factor makes at least one of these sums nonfinite, including
/// infinity times zero. If a sum overflows on finite inputs, keep that
/// result after checking the original factors. Until then C is untouched.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn checked_strip<const R: usize, const H: usize, const W: usize>(
    c: &mut [f64],
    a: &[f64],
    b: &[f64],
    k: usize,
) -> bool {
    let left = &a.as_chunks::<MR>().0[..k * R];
    let mut first = [[[0.; MR]; R]; W];
    let tile = first.as_flattened_mut();
    overwrite_columns::<R, H, W>(tile, left, b, k);
    let rest = &b[W * k..];
    if !super::stream::finite_product_strip::<R, W>(tile, rest)
        && !super::x86_avx2_blas12::finite_strips([a, b])
    {
        return false;
    }
    let (head, tail) = c.as_chunks_mut::<MR>().0.split_at_mut(tile.len());
    head.copy_from_slice(tile);
    if R == 1 {
        overwrite_columns::<1, 1, 4>(tail, left, rest, k);
    } else if R == 3 {
        overwrite_columns::<3, 3, 2>(tail, left, rest, k);
    } else {
        overwrite_pairs::<R>(tail, left, rest, k);
    }
    true
}

/// A single four-lane strip does not fill an MR tile. For SYRK the
/// right operand is the current strip itself, with no second load.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_four(c: &mut [f64], a: &[f64], b: Option<&[f64]>) {
    let left = a.as_chunks::<4>().0;
    for (j, out) in c
        .as_chunks_mut::<4>()
        .0
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let mut acc = [_mm256_setzero_pd(); 4];
        for (p, x) in left.iter().enumerate() {
            let v = loadu_pd4(x);
            for col in 0..4 {
                let right = if let Some(b) = b {
                    b[(4 * j + col) * left.len() + p]
                } else {
                    x[col]
                };
                acc[col] = _mm256_fmadd_pd(v, _mm256_set1_pd(right), acc[col]);
            }
        }
        for col in 0..4 {
            storeu_pd4(&mut out[col], acc[col]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_full_strips(c: &mut [f64], a: &[f64], b: &[f64], m: usize, n: usize, k: usize) {
    let (a, _) = a.as_chunks::<MR>();
    let (c, _) = c.as_chunks_mut::<MR>();
    let c = &mut c[..(n / 4 * 4) * (m / MR)];
    // Small products use a fixed column height in MR units. A thin B
    // can also reach this kernel with more than four strips of A.
    match m / MR {
        1 => overwrite_columns::<1, 1, 4>(c, a, b, k),
        2 => overwrite_pairs::<2>(c, a, b, k),
        3 => overwrite_columns::<3, 3, 2>(c, a, b, k),
        4 => overwrite_pairs::<4>(c, a, b, k),
        rows => {
            for strip in 0..n / 4 {
                let (b0, rest) = b[4 * strip * k..].split_at(k);
                let (b1, rest) = rest.split_at(k);
                let (b2, rest) = rest.split_at(k);
                let b3 = &rest[..k];
                let out = &mut c[4 * strip * rows..4 * (strip + 1) * rows];
                for ir in 0..rows {
                    let mut acc = [[_mm256_setzero_pd(); 2]; 4];
                    for p in 0..k {
                        rank1_update_8x4!(acc, a[p * rows + ir], b0[p], b1[p], b2[p], b3[p]);
                    }
                    overwrite_col8(&mut out[ir], acc[0]);
                    overwrite_col8(&mut out[rows + ir], acc[1]);
                    overwrite_col8(&mut out[2 * rows + ir], acc[2]);
                    overwrite_col8(&mut out[3 * rows + ir], acc[3]);
                }
            }
        }
    }
}

/// Keep twelve independent YMM accumulators for a 16x3 tile. Use
/// groups of six columns so the remainder takes only 16x2 tiles.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_pairs<const R: usize>(c: &mut [[f64; MR]], a: &[[f64; MR]], b: &[f64], k: usize) {
    let cols = c.len() / R / 6 * 6;
    let (left, right) = c.split_at_mut(cols * R);
    overwrite_columns::<R, 2, 3>(left, a, b, k);
    overwrite_columns::<R, 2, 2>(right, a, &b[cols * k..], k);
}

/// R is the number of eight-row strips per column. A tile covers H
/// such strips by W columns. Broadcast B once for all H strips, then
/// stream one four-row vector of A at a time across the accumulators.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn overwrite_columns<const R: usize, const H: usize, const W: usize>(
    c: &mut [[f64; MR]],
    a: &[[f64; MR]],
    mut b: &[f64],
    k: usize,
) {
    debug_assert!(R.is_multiple_of(H) && c.len().is_multiple_of(R * W));
    let a = &a.as_chunks::<R>().0[..k];
    let c = c.as_chunks_mut::<R>().0.as_chunks_mut::<W>().0;
    for out in c {
        let mut cols = [&[][..]; W];
        for col in &mut cols {
            let (head, tail) = b.split_at(k);
            *col = head;
            b = tail;
        }
        for ir in (0..R).step_by(H) {
            let z = _mm256_setzero_pd();
            let mut acc = [[[z; 2]; H]; W];
            for p in 0..k {
                let mut v = [z; W];
                for j in 0..W {
                    v[j] = _mm256_set1_pd(cols[j][p]);
                }
                for i in 0..H {
                    for (half, lanes) in a[p][ir + i].as_chunks::<4>().0.iter().enumerate() {
                        let left = loadu_pd4(lanes);
                        for j in 0..W {
                            acc[j][i][half] = _mm256_fmadd_pd(left, v[j], acc[j][i][half]);
                        }
                    }
                }
            }
            for j in 0..W {
                for i in 0..H {
                    overwrite_col8(&mut out[j][ir + i], acc[j][i]);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose4(v: [__m256d; 4]) -> [__m256d; 4] {
    use std::arch::x86_64::{_mm256_permute2f128_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd};
    let t0 = _mm256_unpacklo_pd(v[0], v[1]);
    let t1 = _mm256_unpackhi_pd(v[0], v[1]);
    let t2 = _mm256_unpacklo_pd(v[2], v[3]);
    let t3 = _mm256_unpackhi_pd(v[2], v[3]);
    [
        _mm256_permute2f128_pd::<0x20>(t0, t2),
        _mm256_permute2f128_pd::<0x20>(t1, t3),
        _mm256_permute2f128_pd::<0x31>(t0, t2),
        _mm256_permute2f128_pd::<0x31>(t1, t3),
    ]
}

#[target_feature(enable = "avx2,fma")]
fn checked_symmetric(dst: &mut [f64], a: MatRef<'_, f64>, panels: bool) -> bool {
    if !panels {
        return checked_compact(dst, a.as_storage_slice(), a.nrows(), a.ncols());
    }
    if a.row_stride() == 1 {
        gram_rows::<1>(dst, a.transpose())
    } else {
        gram_rows::<2>(dst, a.transpose())
    }
}

/// Vector form of products::ordinary. Shift away the sign, subtract
/// `2*FIRST` modulo `2^64`, then accept offsets below `2*(END-FIRST)` or
/// either zero. The bound has 32 zero low bits, so maxima of the high
/// u32 halves suffice. Index only live entries, even when S = 2.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn ordinary_rows<const S: usize>(data: &[f64], stride: usize, n: usize) -> bool {
    use crate::products::{END, FIRST, ordinary};
    use std::arch::x86_64::{
        _mm256_andnot_si256, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmpeq_epi64,
        _mm256_max_epu32, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_slli_epi64,
        _mm256_sub_epi64,
    };
    let mut high = _mm256_setzero_si256();
    let mut clean = true;
    let mut scan = |v: [f64; 4]| {
        let bits = _mm256_slli_epi64::<1>(_mm256_castpd_si256(loadu_pd4(&v)));
        let zero = _mm256_cmpeq_epi64(bits, _mm256_setzero_si256());
        let offset = _mm256_sub_epi64(bits, _mm256_set1_epi64x((2 * FIRST) as i64));
        high = _mm256_max_epu32(high, _mm256_andnot_si256(zero, offset));
    };
    for row in data.chunks(stride) {
        for i in (0..n / 16 * 16).step_by(16) {
            let b = &row[i * S..=(i + 15) * S];
            for t in 0..4 {
                scan(std::array::from_fn(|l| b[(4 * t + l) * S]));
            }
        }
        for i in (n / 16 * 16..n / 4 * 4).step_by(4) {
            let b = &row[i * S..=(i + 3) * S];
            scan(std::array::from_fn(|l| b[l * S]));
        }
        for i in n / 4 * 4..n {
            clean &= ordinary(row[i * S]);
        }
    }
    let mut maxima = [0.0; 4];
    storeu_pd4(&mut maxima, _mm256_castsi256_pd(high));
    clean && maxima.iter().all(|v| v.to_bits() < 2 * (END - FIRST))
}

/// An 8×4 panel. A diagonal panel also owns the lower 4×4 corner.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gram_row_tile<const S: usize, const DIAG: bool>(
    c: &mut [f64],
    x: &[f64],
    stride: usize,
    depth: usize,
    n: usize,
    i: usize,
    j: usize,
) {
    let z = _mm256_setzero_pd();
    let mut acc = [[z; 2]; 4];
    let mut bottom = [z; 4];
    for t in 0..depth {
        let v = &x[t * stride + S * j..=t * stride + S * (j + 3)];
        let y = &x[t * stride + S * i..=t * stride + S * (i + 7)];
        let a: [f64; 8] = std::array::from_fn(|l| y[l * S]);
        rank1_update_8x4!(acc, a, v[0], v[S], v[2 * S], v[3 * S]);
        if DIAG {
            let low = loadu_pd4(&a.as_chunks::<4>().0[1]);
            for l in 0..4 {
                bottom[l] = _mm256_fmadd_pd(low, _mm256_set1_pd(a[l + 4]), bottom[l]);
            }
        }
    }
    // The last tile may start up to four rows earlier. Only its fresh
    // rows and the columns to the left of the diagonal tile are committed.
    let skip = i.next_multiple_of(MR) - i;
    let width = if DIAG { 4 } else { (i - j).min(4) };
    for l in 0..width {
        let mut add = [0.0; MR];
        overwrite_col8(&mut add, acc[l]);
        for r in skip..MR {
            c[(j + l) * n + i + r] += add[r];
        }
        if DIAG {
            let mut a = [0.0; 4];
            storeu_pd4(&mut a, bottom[l]);
            for r in 0..4 {
                c[(j + 4 + l) * n + i + 4 + r] += a[r];
            }
        }
    }
}

/// Broadcast a remaining feature against H groups of four earlier
/// features. The first group also contributes the diagonal.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gram_row_tail<const S: usize, const H: usize>(
    c: &mut [f64],
    x: &[f64],
    stride: usize,
    depth: usize,
    n: usize,
    i: usize,
    j: usize,
) {
    let mut acc = [_mm256_setzero_pd(); H];
    let mut diag = 0.0;
    for t in 0..depth {
        let y = &x[t * stride + S * i..=t * stride + S * (i + 4 * H - 1)];
        let b = x[t * stride + S * j];
        let b1 = _mm256_set1_pd(b);
        for l in 0..H {
            let a: [f64; 4] = std::array::from_fn(|k| y[(l * 4 + k) * S]);
            acc[l] = _mm256_fmadd_pd(loadu_pd4(&a), b1, acc[l]);
        }
        diag = b.mul_add(b, diag);
    }
    for l in 0..H {
        let mut a = [0.0; 4];
        storeu_pd4(&mut a, acc[l]);
        for r in 0..4 {
            c[(i + 4 * l + r) * n + j] += a[r];
        }
    }
    if i == 0 {
        c[j * n + j] += diag;
    }
}

/// Keep the packed SYRK order: sequential FMAs inside each KC panel,
/// then add panel sums in order. All validation precedes the first store.
#[target_feature(enable = "avx2,fma")]
fn gram_rows<const S: usize>(out: &mut [f64], x: MatRef<'_, f64>) -> bool {
    let (k, n) = x.shape();
    let stride = x.row_stride();
    let data = x.as_storage_slice();
    if !ordinary_rows::<S>(data, stride, n) {
        return false;
    }
    out.fill(0.0);
    // Shift the last 8-row tile back to cover a 4..7-row remainder.
    // A shorter remainder uses one broadcast per remaining feature.
    let end = if n % MR >= 4 { n } else { n / MR * MR };
    for panel in (0..k).step_by(KC) {
        let depth = (k - panel).min(KC);
        let x = &data[panel * stride..];
        for i in (0..end).step_by(MR) {
            let i = i.min(n - MR);
            gram_row_tile::<S, true>(out, x, stride, depth, n, i, i);
            for j in (0..i).step_by(4) {
                gram_row_tile::<S, false>(out, x, stride, depth, n, i, j);
            }
        }
        for j in end..n {
            for i in (0..end / 16 * 16).step_by(16) {
                gram_row_tail::<S, 4>(out, x, stride, depth, n, i, j);
            }
            if !end.is_multiple_of(16) {
                gram_row_tail::<S, 2>(out, x, stride, depth, n, end - 8, j);
            }
            for i in end..j {
                let mut s = 0.0;
                for t in 0..depth {
                    s = x[t * stride + S * i].mul_add(x[t * stride + S * j], s);
                }
                out[i * n + j] += s;
            }
        }
    }
    for j in 0..n {
        for i in j + 1..n {
            out[i * n + j] = out[j * n + i];
        }
    }
    true
}

#[target_feature(enable = "avx2,fma")]
fn checked_compact(c: &mut [f64], a: &[f64], n: usize, k: usize) -> bool {
    if !super::x86_avx2_blas12::finite_strips([a]) {
        return false;
    }
    if n == 4 {
        overwrite_four(c, a, None);
        return true;
    }
    let a = a.as_chunks::<MR>().0;
    let c = c.as_chunks_mut::<MR>().0;
    let rows = n / MR;
    let z = _mm256_setzero_pd();
    for j in 0..rows {
        // One diagonal 8x8 tile comprises an 8x4 panel and a 4x4
        // corner. Each 4x4 diagonal is symmetric by construction:
        // swapping two finite multiplicands leaves each ordered FMA
        // unchanged, including signed zeros and finite-input overflow.
        let mut acc = [[z; 2]; 4];
        let mut bottom = [z; 4];
        for p in 0..k {
            let v = &a[p * rows + j];
            // Interleave each panel column with its corner column so the
            // twelve accumulators and broadcasts fit in the YMM registers.
            let (halves, _) = v.as_chunks::<4>();
            let top = loadu_pd4(&halves[0]);
            let low = loadu_pd4(&halves[1]);
            for l in 0..4 {
                let b = _mm256_set1_pd(v[l]);
                acc[l][0] = _mm256_fmadd_pd(top, b, acc[l][0]);
                acc[l][1] = _mm256_fmadd_pd(low, b, acc[l][1]);
                bottom[l] = _mm256_fmadd_pd(low, _mm256_set1_pd(v[l + 4]), bottom[l]);
            }
        }
        let upper = transpose4([acc[0][1], acc[1][1], acc[2][1], acc[3][1]]);
        let diag = &mut c[j * MR * rows..(j + 1) * MR * rows];
        for l in 0..4 {
            overwrite_col8(&mut diag[l * rows + j], acc[l]);
            overwrite_col8(&mut diag[(l + 4) * rows + j], [upper[l], bottom[l]]);
        }
        // Store each below-diagonal panel and its exact transpose
        // together, avoiding a separate traversal of the output.
        for i in j + 1..rows {
            for h in [0, 4] {
                let mut acc = [[z; 2]; 4];
                for p in 0..k {
                    let v = &a[p * rows + j];
                    rank1_update_8x4!(acc, a[p * rows + i], v[h], v[h + 1], v[h + 2], v[h + 3]);
                }
                let upper0 = transpose4([acc[0][0], acc[1][0], acc[2][0], acc[3][0]]);
                let upper1 = transpose4([acc[0][1], acc[1][1], acc[2][1], acc[3][1]]);
                for l in 0..4 {
                    overwrite_col8(&mut c[(j * MR + h + l) * rows + i], acc[l]);
                    storeu_pd4(
                        &mut c[(i * MR + l) * rows + j].as_chunks_mut::<4>().0[h / 4],
                        upper0[l],
                    );
                    storeu_pd4(
                        &mut c[(i * MR + l + 4) * rows + j].as_chunks_mut::<4>().0[h / 4],
                        upper1[l],
                    );
                }
            }
        }
    }
    true
}

#[target_feature(enable = "avx2,fma")]
fn checked_symmetric_row(c: &mut [f64], a: &[f64], m: usize, k: usize) -> bool {
    use super::packing::{DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX};
    if a.len() <= 256 {
        stage_symmetric::<256>(c, a, m, k)
    } else if a.len() <= 1024 {
        stage_symmetric::<1024>(c, a, m, k)
    } else {
        stage_symmetric::<{ DIRECT_SMALL_DIM_MAX * DIRECT_SMALL_K_MAX }>(c, a, m, k)
    }
}

/// Transpose a row-major input once for all panels. Isolate the bounded
/// stack frame (2 KiB for short inputs, at most 16 KiB otherwise) from
/// the column-major path. Only the active prefix reaches the scan.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn stage_symmetric<const N: usize>(c: &mut [f64], a: &[f64], m: usize, k: usize) -> bool {
    let mut t = [0.0_f64; N];
    let dst = t[..a.len()].as_chunks_mut::<4>().0;
    let stride = m / 4;
    for j in 0..stride {
        let (a0, rest) = a[4 * j * k..].split_at(k);
        let (a1, rest) = rest.split_at(k);
        let (a2, rest) = rest.split_at(k);
        let a3 = &rest[..k];
        for p in 0..k / 4 {
            let v = transpose4([
                loadu_pd4(&a0.as_chunks::<4>().0[p]),
                loadu_pd4(&a1.as_chunks::<4>().0[p]),
                loadu_pd4(&a2.as_chunks::<4>().0[p]),
                loadu_pd4(&a3.as_chunks::<4>().0[p]),
            ]);
            for l in 0..4 {
                storeu_pd4(&mut dst[(p * 4 + l) * stride + j], v[l]);
            }
        }
        for p in k / 4 * 4..k {
            dst[p * stride + j] = [a0[p], a1[p], a2[p], a3[p]];
        }
    }
    checked_compact(c, &t[..a.len()], m, k)
}

/// Zero-pack direct `m x 4` column-major AVX2+FMA strip (`8x4` + `4x4` + `2x4` + `1x4`) loading
/// strictly active lanes (`0` stack zeroing, `0` padded-lane `0 * Inf` bleed).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn direct_col_strip4_avx2_fma(
    cols: [&mut [f64]; 4],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    j_base: usize,
) {
    let [c0, c1, c2, c3] = cols;
    let m = c0.len();
    let k = b.nrows();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);

    // Resolve the four column bases once. A single offset advances all streams,
    // including a transposed operand. Keep the broadcasts in the FMA loop so no
    // call crosses a live YMM accumulator (an out-of-line closure spills all eight).
    let b0 = rhs_col(b, j_base);
    let b1 = rhs_col(b, j_base + 1);
    let b2 = rhs_col(b, j_base + 2);
    let b3 = rhs_col(b, j_base + 3);
    let rs = b.row_stride();

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let mut acc = [[_mm256_setzero_pd(); 2]; 4];
        // Unroll in increasing depth order, without reassociating the dot products.
        macro_rules! step {
            ($p:expr) => {{
                let p = $p;
                let off = p * lda + ir;
                let t = p * rs;
                rank1_update_8x4!(acc, a_data[off..off + 8], b0[t], b1[t], b2[t], b3[t]);
            }};
        }
        let mut p = 0;
        while p + 2 <= k {
            step!(p);
            step!(p + 1);
            p += 2;
        }
        if p < k {
            step!(p);
        }
        macro_rules! commit {
            ($c:ident, $j:literal) => {
                commit_col8_avx2(
                    &mut $c[ir..ir + 8],
                    acc[$j][0],
                    acc[$j][1],
                    alpha_v4,
                    beta_v4,
                    beta,
                    true,
                )
            };
        }
        commit!(c0, 0);
        commit!(c1, 1);
        commit!(c2, 2);
        commit!(c3, 3);
        ir += 8;
    }

    if ir + 4 <= m {
        let z = _mm256_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            let a0 = loadu_pd4(&ac[0]);
            let t = p * rs;
            acc0 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b0[t]), acc0);
            acc1 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b1[t]), acc1);
            acc2 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b2[t]), acc2);
            acc3 = _mm256_fmadd_pd(a0, _mm256_set1_pd(b3[t]), acc3);
        }
        commit_col4_avx2(&mut c0[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c1[ir..ir + 4], acc1, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c2[ir..ir + 4], acc2, alpha_v4, beta_v4, beta);
        commit_col4_avx2(&mut c3[ir..ir + 4], acc3, alpha_v4, beta_v4, beta);
        ir += 4;
    }

    if ir + 2 <= m {
        let z = _mm_setzero_pd();
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            let a0 = loadu_pd2(&ac[0]);
            let t = p * rs;
            acc0 = _mm_fmadd_pd(a0, _mm_set1_pd(b0[t]), acc0);
            acc1 = _mm_fmadd_pd(a0, _mm_set1_pd(b1[t]), acc1);
            acc2 = _mm_fmadd_pd(a0, _mm_set1_pd(b2[t]), acc2);
            acc3 = _mm_fmadd_pd(a0, _mm_set1_pd(b3[t]), acc3);
        }
        commit_col2_avx2(&mut c0[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c1[ir..ir + 2], acc1, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c2[ir..ir + 2], acc2, alpha_v2, beta_v2, beta);
        commit_col2_avx2(&mut c3[ir..ir + 2], acc3, alpha_v2, beta_v2, beta);
        ir += 2;
    }

    if ir < m {
        let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for p in 0..k {
            let av = a_data[p * lda + ir];
            let t = p * rs;
            s0 = av.mul_add(b0[t], s0);
            s1 = av.mul_add(b1[t], s1);
            s2 = av.mul_add(b2[t], s2);
            s3 = av.mul_add(b3[t], s3);
        }
        commit_scalar_entry(&mut c0[ir], s0, alpha, beta, true);
        commit_scalar_entry(&mut c1[ir], s1, alpha, beta, true);
        commit_scalar_entry(&mut c2[ir], s2, alpha, beta, true);
        commit_scalar_entry(&mut c3[ir], s3, alpha, beta, true);
    }
}

/// Zero-pack direct `m x 1` column-major AVX2+FMA strip for `1..3` trailing columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn direct_col_strip1_avx2_fma(
    col: &mut [f64],
    alpha: f64,
    beta: f64,
    a_data: &[f64],
    lda: usize,
    b: MatRef<'_, f64>,
    j_col: usize,
) {
    let m = col.len();
    let k = b.nrows();
    let alpha_v4 = _mm256_set1_pd(alpha);
    let beta_v4 = _mm256_set1_pd(beta);
    let alpha_v2 = _mm_set1_pd(alpha);
    let beta_v2 = _mm_set1_pd(beta);
    let b0 = rhs_col(b, j_col);
    let rs = b.row_stride();

    let mut ir = 0_usize;
    while ir + 8 <= m {
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 8].as_chunks::<4>();
            let bv = _mm256_set1_pd(b0[p * rs]);
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), bv, acc0);
            acc1 = _mm256_fmadd_pd(loadu_pd4(&ac[1]), bv, acc1);
        }
        commit_col8_avx2(
            &mut col[ir..ir + 8],
            acc0,
            acc1,
            alpha_v4,
            beta_v4,
            beta,
            true,
        );
        ir += 8;
    }
    if ir + 4 <= m {
        let mut acc0 = _mm256_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 4].as_chunks::<4>();
            acc0 = _mm256_fmadd_pd(loadu_pd4(&ac[0]), _mm256_set1_pd(b0[p * rs]), acc0);
        }
        commit_col4_avx2(&mut col[ir..ir + 4], acc0, alpha_v4, beta_v4, beta);
        ir += 4;
    }
    if ir + 2 <= m {
        let mut acc0 = _mm_setzero_pd();
        for p in 0..k {
            let a_off = p * lda + ir;
            let (ac, _) = a_data[a_off..a_off + 2].as_chunks::<2>();
            acc0 = _mm_fmadd_pd(loadu_pd2(&ac[0]), _mm_set1_pd(b0[p * rs]), acc0);
        }
        commit_col2_avx2(&mut col[ir..ir + 2], acc0, alpha_v2, beta_v2, beta);
        ir += 2;
    }
    if ir < m {
        let mut s0 = 0.0_f64;
        for p in 0..k {
            s0 = a_data[p * lda + ir].mul_add(b0[p * rs], s0);
        }
        commit_scalar_entry(&mut col[ir], s0, alpha, beta, true);
    }
}

/// Attempt zero-pack direct register-tiled AVX2+FMA GEMM on small column-major `C` when `A` has
/// unit-strided columns. The right-hand operand can use any valid stride pair.
#[target_feature(enable = "avx2,fma")]
pub(super) fn try_gemm_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    let m = c.nrows();
    let n = c.ncols();
    if !c.is_col_major() || (m > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };
    let mut jr = 0_usize;
    if m.is_multiple_of(MR)
        && n >= 4
        && alpha == 1.0
        && beta == 0.0
        && lda == m
        && let Some(b_data) = b.try_as_col_major_slice()
        && let Some(out) = c.try_as_col_major_slice_mut()
    {
        overwrite_full_strips(out, a_data, b_data, m, n, a.ncols());
        jr = n / 4 * 4;
    }
    while jr + 4 <= n {
        let Some(cols4) = c.col_slices_4_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip4_avx2_fma(cols4, alpha, beta, a_data, lda, b, jr);
        jr += 4;
    }
    while jr < n {
        let Some(col1) = c.col_slice_mut(0, jr, m) else {
            return false;
        };
        direct_col_strip1_avx2_fma(col1, alpha, beta, a_data, lda, b, jr);
        jr += 1;
    }
    true
}

/// Attempt zero-pack direct register-tiled AVX2+FMA lower-triangle SYRK ($C \leftarrow \beta C + \alpha A A^\top$,
/// writing strictly `i >= j`) on small `n <= 32, k <= 64` matrices without stack packing.
#[target_feature(enable = "avx2,fma")]
pub(super) fn try_syrk_lower_direct_small_avx2_fma(
    beta: f64,
    c: &mut MatMut<'_, f64>,
    alpha: f64,
    a: MatRef<'_, f64>,
) -> bool {
    let n = c.nrows();
    let k = a.ncols();
    if !c.is_col_major() || (n > 1 && c.row_stride() != 1) {
        return false;
    }
    let Some((a_data, lda)) = a.try_strided_col_major() else {
        return false;
    };

    let mut jr = 0_usize;
    while jr + 4 <= n {
        // 1. Diagonal 4x4 lower-triangular block `jr..jr+4, jr..jr+4` in 4 YMM accumulators.
        let z = _mm256_setzero_pd();
        let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
        for p in 0..k {
            let off = p * lda + jr;
            let (ac, _) = a_data[off..off + 4].as_chunks::<4>();
            let av = loadu_pd4(&ac[0]);
            d0 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][0]), d0);
            d1 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][1]), d1);
            d2 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][2]), d2);
            d3 = _mm256_fmadd_pd(av, _mm256_set1_pd(ac[0][3]), d3);
        }
        let mut diag_cols = [[0.0_f64; 4]; 4];
        storeu_pd4(&mut diag_cols[0], d0);
        storeu_pd4(&mut diag_cols[1], d1);
        storeu_pd4(&mut diag_cols[2], d2);
        storeu_pd4(&mut diag_cols[3], d3);

        let Some(cols_diag) = c.col_slices_4_mut(jr, jr, 4) else {
            return false;
        };
        for (dj, col_dst) in cols_diag.into_iter().enumerate() {
            for di in dj..4 {
                commit_scalar_entry(&mut col_dst[di], diag_cols[dj][di], alpha, beta, true);
            }
        }

        // 2. Strictly-below-diagonal `(n - jr - 4) x 4` block via direct 4-column AVX2 GEMM!
        let rem = n - (jr + 4);
        if rem > 0 {
            let Some(cols_sub) = c.col_slices_4_mut(jr + 4, jr, rem) else {
                return false;
            };
            direct_col_strip4_avx2_fma(
                cols_sub,
                alpha,
                beta,
                &a_data[jr + 4..],
                lda,
                a.transpose(),
                jr,
            );
        }
        jr += 4;
    }

    while jr < n {
        let rem_inc = n - jr;
        let Some(col_dst) = c.col_slice_mut(jr, jr, rem_inc) else {
            return false;
        };
        direct_col_strip1_avx2_fma(col_dst, alpha, beta, &a_data[jr..], lda, a.transpose(), jr);
        jr += 1;
    }
    true
}

/// A 4 x 2 tile of four-lane dot products on contiguous sample ranges.
/// The lower-triangle convention multiplies the weights into the right
/// operand first. Signed weights therefore follow the scalar FMA oracle.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gram_tile(
    a: &[f64],
    b: &[f64],
    stride: usize,
    depth: usize,
    weights: Option<&[f64]>,
) -> [[f64; 4]; 2] {
    use super::x86_avx2_blas12::hsum4_pd;

    let x0 = a[..depth].as_chunks::<4>().0;
    let x1 = a[stride..stride + depth].as_chunks::<4>().0;
    let x2 = a[2 * stride..2 * stride + depth].as_chunks::<4>().0;
    let x3 = a[3 * stride..3 * stride + depth].as_chunks::<4>().0;
    let y0 = b[..depth].as_chunks::<4>().0;
    let y1 = b[stride..stride + depth].as_chunks::<4>().0;
    let weights = weights.map(|w| w[..depth].as_chunks::<4>().0);
    let [
        mut c00,
        mut c10,
        mut c20,
        mut c30,
        mut c01,
        mut c11,
        mut c21,
        mut c31,
    ] = [_mm256_setzero_pd(); 8];
    for p in 0..x0.len() {
        let a0 = loadu_pd4(&x0[p]);
        let a1 = loadu_pd4(&x1[p]);
        let a2 = loadu_pd4(&x2[p]);
        let a3 = loadu_pd4(&x3[p]);
        let mut b0 = loadu_pd4(&y0[p]);
        let mut b1 = loadu_pd4(&y1[p]);
        if let Some(w) = weights {
            let weight = loadu_pd4(&w[p]);
            b0 = _mm256_mul_pd(b0, weight);
            b1 = _mm256_mul_pd(b1, weight);
        }
        c00 = _mm256_fmadd_pd(a0, b0, c00);
        c10 = _mm256_fmadd_pd(a1, b0, c10);
        c20 = _mm256_fmadd_pd(a2, b0, c20);
        c30 = _mm256_fmadd_pd(a3, b0, c30);
        c01 = _mm256_fmadd_pd(a0, b1, c01);
        c11 = _mm256_fmadd_pd(a1, b1, c11);
        c21 = _mm256_fmadd_pd(a2, b1, c21);
        c31 = _mm256_fmadd_pd(a3, b1, c31);
    }
    [hsum4_pd(c00, c10, c20, c30), hsum4_pd(c01, c11, c21, c31)]
}

const GRAM_PARTS: usize = 8;
const GRAM_DEPTH: usize = if cfg!(miri) { 8 } else { 128 };

/// Independent of thread count. Each part owns one column-major partial
/// result and streams the original rows without allocating a packed copy.
#[target_feature(enable = "avx2,fma")]
fn gram_part(
    _features: &GramAvx2,
    c: &mut [f64],
    a: &[f64],
    stride: usize,
    n: usize,
    samples: std::ops::Range<usize>,
    weights: Option<&[f64]>,
) {
    c.fill(0.0);
    let end = samples.end;
    for p in samples.step_by(GRAM_DEPTH) {
        let depth = (end - p).min(GRAM_DEPTH);
        let w = weights.map(|w| &w[p..p + depth]);
        for i in (0..n).step_by(4) {
            let left = &a[i * stride + p..];
            for j in (0..i + 4).step_by(2) {
                let right = &a[j * stride + p..];
                let [lo, hi] = gram_tile(left, right, stride, depth, w);
                let dst = &mut c[j * n + i..];
                for row in 0..4 {
                    dst[row] += lo[row];
                    dst[row + n] += hi[row];
                }
            }
        }
    }
}

/// The iterator hands out disjoint mutable slices. Only parallel workers
/// lock it, once per part or strip, releasing it before any arithmetic.
fn run_gram_jobs<'a>(
    jobs: impl Iterator<Item = (usize, &'a mut [f64])> + Send,
    workers: usize,
    run: impl Fn(usize, &mut [f64]) + Sync,
) {
    if workers > 1 {
        let queue = std::sync::Mutex::new(jobs);
        linearspan_core::execute_chunks(Par::Threads(workers), workers, 1, |_, _| {
            loop {
                let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((index, dst)) = next else { break };
                run(index, dst);
            }
        });
    } else {
        for (index, dst) in jobs {
            run(index, dst);
        }
    }
}

/// Only constructed after runtime detection, including in direct kernel tests.
pub(super) struct GramAvx2(());

impl GramAvx2 {
    pub(super) fn detect() -> Option<Self> {
        super::x86_avx2::has_avx2_fma().then_some(Self(()))
    }

    /// Full replacement XᵀX or XᵀWX using A = Xᵀ. Dimensions, weights and
    /// finite inputs have already been checked by the public entry point.
    pub(super) fn try_gram(
        &self,
        mut out: MatMut<'_, f64>,
        a: MatRef<'_, f64>,
        weights: Option<&[f64]>,
        par: Par,
        ws: &mut Workspace,
    ) -> linearspan_core::Result<bool> {
        let (n, k) = a.shape();
        if n < 4 || !n.is_multiple_of(4) {
            return Ok(false);
        }
        let Some((data, stride)) = a.try_strided_row_major() else {
            return Ok(false);
        };
        let tall = n <= 64 && k >= GRAM_DEPTH * GRAM_PARTS;
        let (min_rows, min_depth) = if cfg!(miri) { (4, 8) } else { (64, 256) };
        if !tall
            && (weights.is_some()
                || !(min_rows..=512).contains(&n)
                || !(min_depth..=1536).contains(&k)
                || !k.is_multiple_of(4))
        {
            return Ok(false);
        }
        #[cfg(feature = "rayon")]
        let workers =
            super::packing::resolve_blis_par_slabs(n, n, k, true, par, if tall { k } else { n });
        #[cfg(not(feature = "rayon"))]
        let workers = {
            let _ = par;
            1
        };

        if !tall {
            let Some(flat) = out.try_as_row_major_slice_mut() else {
                return Ok(false);
            };
            // Longest strips first for load balance. Each strip owns four rows.
            let strips = flat.chunks_exact_mut(4 * n).enumerate().rev();
            run_gram_jobs(strips, workers, |index, dst| {
                // SAFETY: Self proves AVX2+FMA. dst is an exclusive strip of
                // four rows, disjoint from the shared input. The tile uses only
                // bounds-checked slices and unaligned vector loads.
                unsafe { row_gram_strip(self, dst, data, stride, n, k, index * 4) };
            });
            super::packing::mirror_lower_to_upper(&mut out);
            return Ok(true);
        }
        // Bounded by 64 * 64 * 8 doubles. Since n is a multiple of four,
        // every disjoint part starts on a 64-byte boundary.
        let (partials, _) = ws.try_alloc::<f64>(GRAM_PARTS * n * n)?;
        let pieces = partials.chunks_exact_mut(n * n).enumerate();
        let vector_end = k / 4 * 4;
        let blocks = vector_end.div_ceil(GRAM_DEPTH);
        run_gram_jobs(pieces, workers.min(GRAM_PARTS), |t, dst| {
            let begin = blocks * t / GRAM_PARTS * GRAM_DEPTH;
            let end = (blocks * (t + 1) / GRAM_PARTS * GRAM_DEPTH).min(vector_end);
            // SAFETY: Self proves AVX2+FMA. Each exclusive partial result
            // is disjoint from the shared validated input. The kernel uses
            // only bounds-checked slices and unaligned vector loads.
            unsafe { gram_part(self, dst, data, stride, n, begin..end, weights) };
        });

        let (sum, rest) = partials.split_at_mut(n * n);
        for chunk in rest.chunks_exact(n * n) {
            for (acc, &v) in sum.iter_mut().zip(chunk) {
                *acc += v;
            }
        }
        for j in 0..n {
            for i in j..n {
                let mut v = sum[i + j * n];
                for t in vector_end..k {
                    let y = a[(j, t)];
                    v = a[(i, t)].mul_add(weights.map_or(y, |w| w[t] * y), v);
                }
                // A lane can overflow even if alternating signed terms
                // cancel in sample order. Retry the packed kernel without
                // changing the output when the new reduction loses finiteness.
                if !v.is_finite() {
                    return Ok(false);
                }
                sum[i + j * n] = v;
            }
        }
        for j in 0..n {
            for i in j..n {
                out[(i, j)] = sum[i + j * n];
                out[(j, i)] = sum[i + j * n];
            }
        }
        Ok(true)
    }
}

/// Four independent dots against three right-hand rows share each
/// input load. Reduce each dot in exactly the same four-lane order as gram_tile.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gram_tile_4x3(a: &[f64], b: &[f64], stride: usize, depth: usize) -> [[f64; 4]; 3] {
    use super::x86_avx2_blas12::hsum4_pd;
    let x0 = a[..depth].as_chunks::<4>().0;
    let x1 = a[stride..stride + depth].as_chunks::<4>().0;
    let x2 = a[2 * stride..2 * stride + depth].as_chunks::<4>().0;
    let x3 = a[3 * stride..3 * stride + depth].as_chunks::<4>().0;
    let y0 = b[..depth].as_chunks::<4>().0;
    let y1 = b[stride..stride + depth].as_chunks::<4>().0;
    let y2 = b[2 * stride..2 * stride + depth].as_chunks::<4>().0;
    let [
        mut c00,
        mut c01,
        mut c02,
        mut c10,
        mut c11,
        mut c12,
        mut c20,
        mut c21,
        mut c22,
        mut c30,
        mut c31,
        mut c32,
    ] = [_mm256_setzero_pd(); 12];
    for p in 0..x0.len() {
        let b0 = loadu_pd4(&y0[p]);
        let b1 = loadu_pd4(&y1[p]);
        let b2 = loadu_pd4(&y2[p]);
        let a0 = loadu_pd4(&x0[p]);
        c00 = _mm256_fmadd_pd(a0, b0, c00);
        c01 = _mm256_fmadd_pd(a0, b1, c01);
        c02 = _mm256_fmadd_pd(a0, b2, c02);
        let a1 = loadu_pd4(&x1[p]);
        c10 = _mm256_fmadd_pd(a1, b0, c10);
        c11 = _mm256_fmadd_pd(a1, b1, c11);
        c12 = _mm256_fmadd_pd(a1, b2, c12);
        let a2 = loadu_pd4(&x2[p]);
        c20 = _mm256_fmadd_pd(a2, b0, c20);
        c21 = _mm256_fmadd_pd(a2, b1, c21);
        c22 = _mm256_fmadd_pd(a2, b2, c22);
        let a3 = loadu_pd4(&x3[p]);
        c30 = _mm256_fmadd_pd(a3, b0, c30);
        c31 = _mm256_fmadd_pd(a3, b1, c31);
        c32 = _mm256_fmadd_pd(a3, b2, c32);
    }
    [
        hsum4_pd(c00, c10, c20, c30),
        hsum4_pd(c01, c11, c21, c31),
        hsum4_pd(c02, c12, c22, c32),
    ]
}

/// Vectorize each dot over consecutive samples.
/// Only the last four columns can write unused strict-upper entries.
#[target_feature(enable = "avx2,fma")]
fn row_gram_strip(
    _features: &GramAvx2,
    c: &mut [f64],
    a: &[f64],
    stride: usize,
    n: usize,
    depth: usize,
    i: usize,
) {
    let left = &a[i * stride..];
    let width = i + 4;
    // Leave zero, one or two pairs so the main loop covers whole triples.
    // Width is at least four, including on the first diagonal strip.
    let triples_end = width - 2 * ((width * 2) % 3);
    for j in (0..triples_end).step_by(3) {
        let [lo, middle, hi] = gram_tile_4x3(left, &a[j * stride..], stride, depth);
        for t in 0..4 {
            c[t * n + j] = lo[t];
            c[t * n + j + 1] = middle[t];
            c[t * n + j + 2] = hi[t];
        }
    }
    for j in (triples_end..width).step_by(2) {
        let [lo, hi] = gram_tile(left, &a[j * stride..], stride, depth, None);
        for t in 0..4 {
            c[t * n + j] = lo[t];
            c[t * n + j + 1] = hi[t];
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::blas3::{gemm_scalar_into, syrk_lower_into, syrk_lower_scalar_into};
    use crate::simd::{gemm_dispatch, packing::DIRECT_SMALL_K_MAX, x86_avx2::has_avx2_fma};
    use linearspan_core::{Mat, MatMut, MatRef, Par, Workspace};

    fn assert_same_bits(got: &[f64], expected: &[f64]) {
        assert_eq!(got.len(), expected.len());
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "offset {i}: expected NaN, got {g}");
            } else {
                assert_eq!(g.to_bits(), e.to_bits(), "offset {i}: {g} != {e}");
            }
        }
    }

    #[test]
    fn checked_stream_visits_every_strip_before_any_write() {
        // Aligned allocation makes these the four possible residues mod 32.
        for offset in 0..4 {
            check_stream_offset(offset);
        }
    }

    fn check_stream_offset(offset: usize) {
        if !has_avx2_fma() {
            return;
        }
        let head = (4 - offset) % 4;
        let (m, n, k) = if cfg!(miri) {
            (32, 29, 13)
        } else {
            (112, 101, 193)
        };
        let run = |c: &mut [f64], a: &MatMut<'_, f64>, b: &Mat<f64>| {
            let (a, b) = (a.as_ref().as_storage_slice(), b.as_ref().as_storage_slice());
            // SAFETY: The runtime check above verifies both features. The
            // compact factors and exclusive output cover the stated extents,
            // n/6 >= m/8 and n <= 2*MC. Array accesses allow unaligned data.
            unsafe { crate::simd::stream::checked_stream(c, a, b, m, n, k) }
        };
        let mut storage = linearspan_core::AlignedVec::<f64>::try_zeroed(offset + m * k).unwrap();
        let data = &mut storage.as_mut_slice()[offset..];
        for (index, x) in data.iter_mut().enumerate() {
            let (i, p) = (index % m, index / m);
            *x = match (i + p) % 13 {
                0 => -0.,
                1 => f64::from_bits(3),
                _ => ((7 * i + p) % 17) as f64 / 8. - 1.,
            };
        }
        let mut a = MatMut::from_col_major_slice_mut(data, m, k).unwrap();
        let mut b = Mat::from_fn(k, n, |p, j| ((19 * p + j) % 31) as f64 / 16. - 1.);
        let mut c = vec![-3.; m * n + 2];
        assert!(run(&mut c[1..=m * n], &a, &b));
        assert_eq!((c[0], c[m * n + 1]), (-3., -3.));
        for j in 0..n {
            for i in 0..m {
                let want = (0..k).fold(0., |sum, p| a[(i, p)].mul_add(b[(p, j)], sum));
                assert_eq!(c[j * m + i + 1].to_bits(), want.to_bits());
            }
        }
        // A transposed output swaps the two input views. A core can
        // decline this tile shape only for an aligned left operand.
        let mut t = Mat::from_fn(m, n, |_, _| f64::NAN);
        let handled = super::try_checked_stream(
            &mut t.as_mut().transpose_mut(),
            b.as_ref().transpose(),
            a.as_ref().transpose(),
        );
        if cfg!(miri) || offset != 0 {
            assert!(handled);
        }
        for (slot, expect) in t.as_ref().as_storage_slice().iter().zip(&c[1..=m * n]) {
            if handled {
                assert_eq!(slot.to_bits(), expect.to_bits());
            } else {
                assert!(slot.is_nan());
            }
        }
        // Neither eligible schedule needs a packing buffer for this
        // product. Check the public frame entry point on the current CPU.
        t.try_as_col_major_slice_mut().unwrap().fill(f64::NAN);
        crate::blas3::gemm_into_with_frame(
            0.,
            t.as_mut(),
            1.,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            Workspace::new().scope(),
        )
        .unwrap();
        assert_same_bits(t.as_ref().as_storage_slice(), &c[1..=m * n]);
        c.fill(-3.);
        b[(0, 0)] = 0.;
        // Include both sides of each join and the last, shortened column.
        for (i, p) in [
            (0, 0),
            (m - 1, k - 1),
            (m / 2, k / 2),
            (head.saturating_sub(1), k - 1),
            (head, k - 1),
            (m - 9 + head, k - 1),
            (m - 8 + head, k - 1),
        ] {
            let old = a[(i, p)];
            a[(i, p)] = f64::INFINITY;
            assert!(!run(&mut c[1..=m * n], &a, &b));
            a[(i, p)] = old;
        }
        for &(p, j) in &[(0, 0), (k - 1, n - 1), (k / 2, n - 6)] {
            let old = b[(p, j)];
            b[(p, j)] = f64::from_bits(0xfff0_0000_0000_0001);
            assert!(!run(&mut c[1..=m * n], &a, &b));
            b[(p, j)] = old;
        }
        // The first witness starts at the first aligned row.
        a[(head, 0)] = f64::MAX;
        b[(0, 0)] = 2.;
        assert!(!run(&mut c[1..=m * n], &a, &b));
        assert!(c.iter().all(|&x| x == -3.));
        let mut out = Mat::zeros(m, n);
        crate::gemm_into(
            0.,
            out.as_mut(),
            1.,
            a.as_ref(),
            b.as_ref(),
            Par::Seq,
            &mut Workspace::new(),
        )
        .unwrap();
        assert_eq!(out[(head, 0)], f64::INFINITY);
    }

    #[test]
    fn compact_strip_covers_each_input_and_rechecks_overflow() {
        if !has_avx2_fma() {
            return;
        }
        let (m, k) = (super::MR, 5);
        for n in 1..=8 {
            let mut a = Mat::zeros(m, k);
            let mut b = Mat::from_fn(k, n, |_, _| f64::MAX);
            let mut c = Mat::from_fn(m, n, |_, _| -1.);
            let run = |c: &mut Mat<f64>, a: &Mat<f64>, b: &Mat<f64>| {
                super::try_overwrite(0., &mut c.as_mut(), 1., a.as_ref(), Some(b.as_ref()))
            };
            // Summing the remaining B columns can overflow even though
            // every product and every requested output is exactly zero.
            assert!(run(&mut c, &a, &b));
            assert_eq!(c, Mat::zeros(m, n));
            c.as_mut().fill(-1.);
            let before = c.clone();
            b.as_mut().fill(1.);
            for j in 0..n {
                b[(k - 1, j)] = f64::INFINITY;
                assert!(!run(&mut c, &a, &b));
                assert_eq!(c, before);
                b[(k - 1, j)] = 1.;
            }
            for i in 0..m {
                a[(i, 0)] = f64::NAN;
                assert!(!run(&mut c, &a, &b));
                assert_eq!(c, before);
                a[(i, 0)] = 0.;
            }
        }
    }

    #[test]
    fn compact_gemm_checks_first_strip_and_remaining_columns_before_writing() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();
        for (m, n) in [(8, 1), (8, 6), (8, 7), (8, 8), (16, 9), (24, 10), (32, 11)] {
            let mut a = Mat::from_fn(m, 5, |i, j| (i + 2 * j) as f64 / 13.);
            let mut b = Mat::from_fn(5, n, |i, j| (i + j) as f64 / 7. - 0.5);
            let mut expected = Mat::zeros(m, n);
            gemm_scalar_into(
                0.,
                expected.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let mut c = Mat::zeros(m, n);
            let run = |c: &mut Mat<f64>, a: &Mat<f64>, b: &Mat<f64>| {
                super::try_overwrite(0., &mut c.as_mut(), 1., a.as_ref(), Some(b.as_ref()))
            };
            assert!(run(&mut c, &a, &b));
            assert_same_bits(
                c.as_ref().as_storage_slice(),
                expected.as_ref().as_storage_slice(),
            );

            // The first product is infinity times zero. Checking only
            // infinities in the computed strip would miss the resulting NaN.
            c.as_mut().fill(-1.);
            let before = c.clone();
            a[(m - 1, 0)] = f64::INFINITY;
            b[(0, 0)] = 0.;
            assert!(!run(&mut c, &a, &b));
            assert_eq!(c, before);

            a[(m - 1, 0)] = 1.;
            b[(4, n - 1)] = f64::from_bits(0x7ff0_0000_0000_0001);
            assert!(!run(&mut c, &a, &b));
            assert_eq!(c, before);

            b[(4, n - 1)] = 1.;
            a[(0, 0)] = f64::MAX;
            b[(0, 0)] = 2.;
            assert!(run(&mut c, &a, &b));
            assert_eq!(c[(0, 0)], f64::INFINITY);
        }
    }

    #[test]
    fn compact_overwrites_preserve_order_and_unaligned_guards() {
        if !has_avx2_fma() {
            return;
        }
        let mut oracle_ws = Workspace::new();
        for (n, k) in [
            (4, 5),
            (8, 1),
            (16, 4),
            (24, 13),
            (32, if cfg!(miri) { 9 } else { DIRECT_SMALL_K_MAX }),
        ] {
            let mut left: Vec<_> = (0..n * k + 2)
                .map(|i| ((17 * i + 13) % 31) as f64 / 11.0 - 1.0)
                .collect();
            left[0] = f64::NAN;
            left[1..4].copy_from_slice(&[f64::MAX, -0.0, f64::from_bits(1)]);
            left[n * k + 1] = f64::INFINITY;
            let right: Vec<_> = (0..n * k + 1)
                .map(|i| ((19 * i + 3) % 37) as f64 / 17.0 - 1.0)
                .collect();
            for row in [false, true] {
                let (ar, ac, br, bc, cr, cc) = if row {
                    (k, 1, n, 1, n, 1)
                } else {
                    (1, n, 1, k, 1, n)
                };
                let a = MatRef::from_strided_slice(&left[1..], n, k, ar, ac).unwrap();
                let b = MatRef::from_strided_slice(&right[1..], k, n, br, bc).unwrap();
                for rhs in [Some(b), None] {
                    let mut got = vec![123.; n * n + 2];
                    got[1..=n * n].fill(f64::NAN);
                    let mut expected = got.clone();
                    let mut c =
                        MatMut::from_strided_slice_mut(&mut got[1..], n, n, cr, cc).unwrap();
                    let oracle =
                        MatMut::from_strided_slice_mut(&mut expected[1..], n, n, cr, cc).unwrap();
                    assert!(super::try_overwrite(-0., &mut c, 1., a, rhs));
                    gemm_scalar_into(
                        0.,
                        oracle,
                        1.,
                        a,
                        rhs.unwrap_or(a.transpose()),
                        Par::Seq,
                        &mut oracle_ws,
                    )
                    .unwrap();
                    assert_same_bits(&got, &expected);
                }
            }
        }
    }

    #[test]
    fn direct_gemm_matches_ordered_fma_with_strides_tails_and_extremes() {
        if !has_avx2_fma() {
            return;
        }
        let mut ws = Workspace::new();
        let mut scalar_ws = Workspace::new();
        let depth = DIRECT_SMALL_K_MAX;
        // (m, n, k, leading dimension of A and C, B row stride, B column stride).
        // Include packed and padded columns, transposes, two non-unit strides,
        // a broadcast row, and all possible counts of trailing columns.
        for (m, n, k, ld, rs, cs) in [
            (8, 7, 1, 8, usize::MAX, 1),
            (16, 9, 5, 16, 1, 5),
            (24, 12, depth, 24, 1, depth),
            (15, 6, 7, 19, 9, 1),
            (23, 7, 4, 25, 2, 11),
            (9, 5, 3, 11, 0, 2),
        ] {
            let mut a = vec![f64::NAN; 1 + ld * k];
            let mut b = vec![f64::NAN; 2 + (k - 1) * rs + (n - 1) * cs];
            for p in 0..k {
                for i in 0..m {
                    a[1 + p * ld + i] = ((i * 19 + p * 17) % 31) as f64 / 13.0 - 1.0;
                }
                for j in 0..n {
                    b[1 + p * rs + j * cs] = ((j * 7 + p * 3) % 13) as f64 / 7.0 - 0.5;
                }
            }
            a[1..7].copy_from_slice(&[
                -0.0,
                f64::from_bits(1),
                f64::MAX,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ]);
            let a = MatRef::from_strided_slice(&a[1..], m, k, 1, ld).unwrap();
            let b = MatRef::from_strided_slice(&b[1..], k, n, rs, cs).unwrap();
            for (alpha, beta) in [(1.0, -0.0), (-0.7, 1.0), (1.2, -0.3)] {
                let mut got = vec![123.0; 2 + ld * n];
                for j in 0..n {
                    got[1 + j * ld..1 + j * ld + m].fill(if beta == 0.0 { f64::NAN } else { 0.43 });
                }
                let mut expected = got.clone();
                let c = MatMut::from_strided_slice_mut(&mut got[1..], m, n, 1, ld).unwrap();
                let oracle =
                    MatMut::from_strided_slice_mut(&mut expected[1..], m, n, 1, ld).unwrap();
                // Exercise raw IEEE-754 kernel parity below the public
                // preflight, which rejects these non-finite operands.
                gemm_dispatch(beta, c, alpha, a, b, Par::Seq, &mut ws).unwrap();
                gemm_scalar_into(beta, oracle, alpha, a, b, Par::Seq, &mut scalar_ws).unwrap();
                // Compare the whole backing store, including unaligned guards and padding.
                assert_same_bits(&got, &expected);
                assert_eq!(ws.capacity_bytes(), 0);
            }
        }
    }

    #[test]
    fn direct_syrk_matches_scalar_and_preserves_upper_triangle() {
        if !has_avx2_fma() {
            return;
        }
        let (n, k) = (19, 11);
        let a = Mat::from_fn(n + 2, k, |i, j| ((17 * i + j) % 31) as f64 / 11.0 - 1.0);
        let a = a.as_ref().subrows(1, n).unwrap();
        let mut got = Mat::from_fn(n, n, |i, j| (n * i + j) as f64 / 17.0);
        let mut expected = got.clone();
        let mut ws = Workspace::new();
        syrk_lower_into(-0.3, got.as_mut(), 1.1, a, Par::Seq, &mut ws).unwrap();
        assert_eq!(ws.capacity_bytes(), 0);
        syrk_lower_scalar_into(-0.3, expected.as_mut(), 1.1, a, Par::Seq, &mut ws).unwrap();
        assert_same_bits(
            got.as_ref().as_storage_slice(),
            expected.as_ref().as_storage_slice(),
        );
    }

    #[test]
    fn gram_row_panels_match_ordered_scalar_fmas_on_strides_and_tails() {
        if !has_avx2_fma() {
            return;
        }
        let k = 2 * super::KC + 3;
        let widths = if cfg!(miri) {
            &[9, 13][..]
        } else {
            &[
                8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 23, 24, 26, 31, 32,
            ][..]
        };
        for &n in widths {
            for (pitch, step) in [(n, 1), (2 * n + 1, 1), (2 * n, 2)] {
                let mut data = vec![f64::NAN; 1 + k * pitch];
                for t in 0..k {
                    for j in 0..n {
                        data[1 + t * pitch + j * step] = ((t * 17 + j * 29) % 97) as f64 / 53. - 1.;
                    }
                }
                data[1] = -0.;
                let x = MatRef::from_strided_slice(&data[1..], k, n, pitch, step).unwrap();
                let mut c = Mat::from_fn(n, n, |_, _| f64::NAN);
                assert!(super::try_overwrite(
                    0.,
                    &mut c.as_mut(),
                    1.,
                    x.transpose(),
                    None
                ));
                for j in 0..n {
                    for i in j..n {
                        let mut want = 0.0_f64;
                        for first in (0..k).step_by(super::KC) {
                            let mut part = 0.;
                            for t in first..(first + super::KC).min(k) {
                                part = x[(t, i)].mul_add(x[(t, j)], part);
                            }
                            want += part;
                        }
                        assert_eq!(want.to_bits(), c[(i, j)].to_bits());
                        assert_eq!(want.to_bits(), c[(j, i)].to_bits());
                    }
                }
                if !cfg!(miri) {
                    let mut row = Mat::zeros_row_major(n, n);
                    crate::gram_xtx_into(row.as_mut(), x, Par::Threads(4), &mut Workspace::new())
                        .unwrap();
                    assert_same_bits(
                        row.as_ref().as_storage_slice(),
                        c.as_ref().as_storage_slice(),
                    );
                }
            }
        }
    }

    #[test]
    fn gram_row_range_scan_rejects_extremes_before_writing() {
        use crate::products::{END, FIRST, ordinary};
        if !has_avx2_fma() {
            return;
        }
        let (n, k) = (21, 2 * super::KC + 1);
        let mut c = Mat::zeros(n, n);
        for step in [1, 2] {
            let pitch = n * step;
            let mut data = vec![0.; k * pitch];
            for (idx, bits) in [
                0,
                1,
                FIRST - 1,
                FIRST,
                END - 1,
                END,
                f64::INFINITY.to_bits(),
                f64::NAN.to_bits(),
            ]
            .into_iter()
            .enumerate()
            {
                for j in [idx, 16 + idx % 4, n - 1] {
                    let v = -f64::from_bits(bits);
                    let offset = (k - 1) * pitch + j * step;
                    data[offset] = v;
                    c.as_mut().fill(42.);
                    let x = MatRef::from_strided_slice(&data, k, n, pitch, step).unwrap();
                    assert_eq!(
                        ordinary(v),
                        super::try_overwrite(0., &mut c.as_mut(), 1., x.transpose(), None)
                    );
                    if !ordinary(v) {
                        assert!(
                            c.as_ref()
                                .as_storage_slice()
                                .iter()
                                .all(|&value| value == 42.)
                        );
                    }
                    data[offset] = 0.;
                }
            }
        }
    }

    #[test]
    fn tall_gram_matches_scalar_lane_order_for_padded_inputs_and_tails() {
        use super::{GRAM_DEPTH, GRAM_PARTS};
        let Some(gram) = super::GramAvx2::detect() else {
            return;
        };
        let mut ws = Workspace::new();
        let n = if cfg!(miri) { 4 } else { 8 };
        for tail in 0..4 {
            let k = GRAM_PARTS * GRAM_DEPTH + 4 + tail;
            let mut x = Mat::from_fn(k + 2, n, |t, i| {
                if t == 0 || t > k {
                    f64::NAN
                } else {
                    ((i * 19 + t * 17) % 31) as f64 / 13.0 - 1.0
                }
            });
            x[(1, 0)] = f64::from_bits(1);
            x[(2, 1)] = -0.0;
            x[(3, 2)] = 1e130;
            x[(3, 3)] = 1e-130;
            let a = x.as_ref().subrows(1, k).unwrap().transpose();
            let w: Vec<f64> = (0..k).map(|t| (t % 11) as f64 / 5.0 - 1.0).collect();
            let mut got = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
            for weights in [None, Some(w.as_slice())] {
                assert!(
                    gram.try_gram(got.as_mut(), a, weights, Par::Seq, &mut ws)
                        .unwrap()
                );
                for j in 0..n {
                    for i in j..n {
                        let end = k - tail;
                        let right = |t: usize| weights.map_or(a[(j, t)], |w| w[t] * a[(j, t)]);
                        let mut expected = 0.0_f64;
                        let blocks = end.div_ceil(GRAM_DEPTH);
                        for part in 0..GRAM_PARTS {
                            let first = blocks * part / GRAM_PARTS;
                            let last = blocks * (part + 1) / GRAM_PARTS;
                            let mut local = 0.0;
                            for b in first..last {
                                let mut s = [0.0; 4];
                                for t in b * GRAM_DEPTH..((b + 1) * GRAM_DEPTH).min(end) {
                                    s[t % 4] = a[(i, t)].mul_add(right(t), s[t % 4]);
                                }
                                local += (s[0] + s[1]) + (s[2] + s[3]);
                            }
                            expected += local;
                        }
                        for t in end..k {
                            expected = a[(i, t)].mul_add(right(t), expected);
                        }
                        assert_eq!(got[(i, j)].to_bits(), expected.to_bits());
                        assert_eq!(got[(j, i)].to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn tall_gram_boundary_matches_both_layouts_and_packed_order_on_integer_data() {
        let Some(gram) = super::GramAvx2::detect() else {
            return;
        };
        let (n, k) = (64, 1024);
        let x = Mat::from_fn(k, n, |t, i| ((t + 7 * i) % 13) as f64 - 6.0);
        let row = x.to_row_major();
        let w: Vec<f64> = (0..k).map(|t| (t % 5) as f64 - 2.0).collect();
        let mut ws = Workspace::new();
        for weights in [None, Some(w.as_slice())] {
            let mut expected = Mat::zeros(n, n);
            if let Some(w) = weights {
                crate::gram_xtwx_into(expected.as_mut(), row.as_ref(), w, Par::Seq, &mut ws)
                    .unwrap();
            } else {
                crate::gram_xtx_into(expected.as_mut(), row.as_ref(), Par::Seq, &mut ws).unwrap();
            }
            for mut out in [Mat::zeros(n, n), Mat::zeros_row_major(n, n)] {
                assert!(
                    gram.try_gram(
                        out.as_mut(),
                        x.as_ref().transpose(),
                        weights,
                        Par::Seq,
                        &mut ws
                    )
                    .unwrap()
                );
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(out[(i, j)].to_bits(), expected[(i, j)].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn tall_gram_rejects_nonfinite_active_inputs_before_writeback() {
        use linearspan_core::Error;
        let n = 4;
        let k = super::GRAM_DEPTH * super::GRAM_PARTS + 1;
        let mut x = Mat::from_fn(k, n, |_, _| 1.0);
        let mut w = vec![1.0; k];
        let mut out = Mat::from_fn(n, n, |_, _| 42.0);
        let mut ws = Workspace::new();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            w[k - 1] = bad;
            assert!(matches!(
                crate::gram_xtwx_into(out.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            w[k - 1] = 1.0;
            x[(k - 1, n - 1)] = bad;
            assert!(matches!(
                crate::gram_xtx_into(out.as_mut(), x.as_ref(), Par::Seq, &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            assert!(matches!(
                crate::gram_xtwx_into(out.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws),
                Err(Error::NonFiniteInput { .. })
            ));
            x[(k - 1, n - 1)] = 1.0;
            assert!(out.as_ref().as_storage_slice().iter().all(|&v| v == 42.0));
        }
    }

    #[test]
    fn tall_gram_cancelling_weights_skip_unsafe_reordering() {
        let n = 4;
        let k = super::GRAM_DEPTH * super::GRAM_PARTS;
        let x = Mat::from_fn(k, n, |_, _| 1.0);
        let w: Vec<f64> = (0..k)
            .map(|t| if t % 2 == 0 { f64::MAX } else { -f64::MAX })
            .collect();
        let mut c = Mat::from_fn(n, n, |_, _| f64::NAN);
        let mut ws = Workspace::new();
        if let Some(gram) = super::GramAvx2::detect() {
            assert!(
                !gram
                    .try_gram(
                        c.as_mut(),
                        x.as_ref().transpose(),
                        Some(&w),
                        Par::Seq,
                        &mut ws
                    )
                    .unwrap()
            );
            assert!(c.as_ref().as_storage_slice().iter().all(|v| v.is_nan()));
        }
        crate::gram_xtwx_into(c.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        assert!(c.as_ref().as_storage_slice().iter().all(|&v| v == 0.0));
    }

    #[cfg(all(feature = "rayon", not(miri)))]
    #[test]
    fn tall_gram_mixed_sign_weights_are_bitwise_deterministic() {
        let (n, k) = (64, 4_099);
        let x = Mat::from_fn(k, n, |t, i| ((i * 37 + t * 19) % 127) as f64 / 65.0 - 1.0);
        let w: Vec<f64> = (0..k).map(|t| (t % 13) as f64 / 6.0 - 1.0).collect();
        let mut ws = Workspace::new();
        for weighted in [false, true] {
            let mut run = |par| {
                let mut c = Mat::zeros(n, n);
                if weighted {
                    crate::gram_xtwx_into(c.as_mut(), x.as_ref(), &w, par, &mut ws).unwrap();
                } else {
                    crate::gram_xtx_into(c.as_mut(), x.as_ref(), par, &mut ws).unwrap();
                }
                c
            };
            let expected = run(Par::Seq);
            for par in [Par::Auto, Par::Threads(1), Par::Threads(2), Par::Threads(4)] {
                assert_same_bits(
                    run(par).as_ref().as_storage_slice(),
                    expected.as_ref().as_storage_slice(),
                );
            }
        }
    }

    #[test]
    fn row_gram_matches_scalar_four_way_for_padded_and_parallel_inputs() {
        let Some(gram) = super::GramAvx2::detect() else {
            return;
        };
        let (n, k) = if cfg!(miri) { (12, 12) } else { (128, 800) };
        let x = Mat::from_fn_row_major(n, k + 3, |i, j| {
            if j == 0 || j > k {
                f64::NAN
            } else {
                ((i * 29 + j * 17) % 113) as f64 / 53.0 - 1.0
            }
        });
        let a = x.as_ref().submatrix(0, 1, n, k).unwrap();
        let (data, stride) = a.try_strided_row_major().unwrap();
        let src = |i: usize| &data[i * stride..i * stride + k];
        let mut got = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
        assert!(
            gram.try_gram(got.as_mut(), a, None, Par::Seq, &mut Workspace::new())
                .unwrap()
        );
        for i in 0..n {
            for j in 0..=i {
                let v = crate::simd::dot_scalar_4way(src(i), src(j));
                assert_eq!(got[(i, j)].to_bits(), v.to_bits());
                assert_eq!(got[(j, i)].to_bits(), v.to_bits());
            }
        }
        let mut threaded = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
        let mut ws = Workspace::new();
        crate::syrk_into(0.0, threaded.as_mut(), 1.0, a, Par::Threads(4), &mut ws).unwrap();
        assert_same_bits(
            got.as_ref().as_storage_slice(),
            threaded.as_ref().as_storage_slice(),
        );
        assert_eq!(ws.capacity_bytes(), 0);
    }
}
