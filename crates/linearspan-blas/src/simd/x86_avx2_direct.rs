//! CPUID cache/hybrid discovery, prefetch hints, single-panel streaming GEMM dispatch,
//! direct Gram and weighted Gram reductions, and vector loads and stores shared across AVX2 tiles.
//! Direct small-matrix and remainder-tile GEMM/SYRK microkernels live in `x86_avx2_small`.
#![allow(
    unsafe_code,
    reason = "CPUID for tile selection, runtime-checked AVX2+FMA kernels, cache hints and unaligned loads and stores on fixed-size array references."
)]
use super::packing::{DIRECT_SMALL_DIM_MAX, DIRECT_SMALL_K_MAX, KC, MR, NR};
pub(super) use super::stream::commit_scalar_entry;
use super::stream::{StripPanel, transpose4};
use super::x86_avx2::{Acc8x6, has_avx2_fma, rank1_update_8x6};
use super::x86_avx2_blas12::finite_strips;
use super::x86_avx2_small::{
    LeftPanel, RightPanel, gemm_tile_colmajor_avx2, overwrite_col8, overwrite_four,
    shift_right_panel,
};
use crate::products::{END, FIRST, ordinary};
use linearspan_core::{MatMut, MatRef, Par, Result, Workspace};
use std::arch::x86_64::{
    __m128d, __m256d, _mm_loadu_pd, _mm_storeu_pd, _mm256_castpd128_pd256, _mm256_castpd256_pd128,
    _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_insertf128_pd, _mm256_loadu_pd, _mm256_mul_pd,
    _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd,
};

/// Query architectural x86_64 cache sizes via CPUID leaves `0x8000_001D` (AMD
/// cache properties), `0x04` (Intel deterministic cache parameters), or fallback
/// `0x8000_0006`. Returns `(l2_per_thread_bytes, l3_total_bytes)` without any
/// CPU-model or vendor-specific hardcoding.
#[cfg(not(miri))]
pub(super) fn detect_cache_sizes() -> (Option<usize>, Option<usize>) {
    if cfg!(target_env = "sgx") {
        return (None, None);
    }
    #[allow(unused_unsafe, reason = "__cpuid is unsafe on the 1.88 MSRV")]
    // SAFETY: x86_64 supports CPUID and SGX/Miri are excluded above; register-only.
    let cpuid = |id| unsafe { std::arch::x86_64::__cpuid(id) };
    #[allow(unused_unsafe, reason = "__cpuid_count is unsafe on the 1.88 MSRV")]
    // SAFETY: x86_64 supports CPUID and SGX/Miri are excluded above; register-only.
    let cpuid_count = |id, sub| unsafe { std::arch::x86_64::__cpuid_count(id, sub) };
    let max_ext = cpuid(0x8000_0000).eax;
    let leaf = if max_ext >= 0x8000_001d && (cpuid(0x8000_0001).ecx & (1 << 22)) != 0 {
        Some(0x8000_001d)
    } else if cpuid(0).eax >= 4 {
        Some(0x04)
    } else {
        None
    };
    let (mut l2, mut l3) = (None, None);
    if let Some(id) = leaf {
        for sub in 0..32_u32 {
            let r = cpuid_count(id, sub);
            let kind = r.eax & 0x1f;
            if kind == 0 {
                break;
            }
            if kind == 2 {
                continue;
            }
            let level = (r.eax >> 5) & 0x7;
            let ways = ((r.ebx >> 22) & 0x3ff) as usize + 1;
            let parts = ((r.ebx >> 12) & 0x3ff) as usize + 1;
            let line = (r.ebx & 0xfff) as usize + 1;
            let sets = r.ecx as usize + 1;
            let sharing = ((r.eax >> 14) & 0xfff) as usize + 1;
            let bytes = ways
                .saturating_mul(parts)
                .saturating_mul(line)
                .saturating_mul(sets);
            if level == 2 && bytes > 0 {
                l2 = Some(bytes / sharing.max(1));
            } else if level == 3 && bytes > 0 {
                l3 = Some(bytes);
            }
        }
        return (l2, l3);
    }
    if max_ext >= 0x8000_0006 {
        let r = cpuid(0x8000_0006);
        let l2_kb = (r.ecx >> 16) as usize;
        let l3_512kb = (r.edx >> 18) as usize;
        l2 = (l2_kb > 0).then(|| l2_kb.saturating_mul(1024));
        l3 = (l3_512kb > 0).then(|| l3_512kb.saturating_mul(512 * 1024));
    }
    (l2, l3)
}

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

/// Single-KC serial overwrite, after the common shape and coefficient checks.
/// Unsupported layouts and wide factors fall back to the usual validators.
#[inline(never)]
pub(crate) fn try_checked_stream(
    c: &mut MatMut<'_, f64>,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> bool {
    use super::packing::STREAM_DIM_MAX;
    let (left, right) = if c.is_row_major() {
        (b.transpose(), a.transpose())
    } else {
        (a, b)
    };
    let (m, n, k) = (left.nrows(), right.ncols(), left.ncols());
    let (min_dim, min_depth) = if cfg!(miri) { (17, 9) } else { (48, 64) };
    if m.min(n) < min_dim
        || m > STREAM_DIM_MAX
        || n > STREAM_DIM_MAX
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
    // above cover every input row and column.
    unsafe { super::stream::checked_stream(c, a, b, m, n, k) }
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
/// Depth sub-block for row-major tall-skinny Gram (`MICRO_KC = 64` in production; `8` under Miri).
/// Keeps the `NR = 6` stack `B` micro-strip (`3 KiB`) and each `MR = 8` `A` strip (`4 KiB`)
/// L1d-resident while amortizing `8 x 6` accumulator commit overhead to `< 3%`.
const ROW_GRAM_DEPTH: usize = if cfg!(miri) {
    8
} else {
    super::packing::MICRO_KC
};
/// Maximum feature width for sample-partitioned row-major Gram (`128` in production; `16` under
/// Miri), derived from portable per-core L2 capacity (`<= 256 KiB`): one partial Gram
/// (`128 * 128 * 8 = 128 KiB`) plus packed `A` (`128 * 65 * 8 = 65 KiB`) plus stack `B`
/// (`3 KiB`) totals `196 KiB < 256 KiB`.
const ROW_GRAM_MAX_N: usize = if cfg!(miri) { 16 } else { 128 };

/// Pack `d` contiguous samples `data[(p + t) * stride .. +n]` into `MR`-wide micro-panels with
/// odd cache-line strip stride (`strip_stride = d | 1`) to eliminate 4 KiB aliasing and L1d
/// set-associativity conflicts on power-of-two input strides. Active entries only are read;
/// tail lanes `n % MR .. MR` are zero-padded.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn pack_row_gram_a(
    pack_a: &mut [[f64; MR]],
    strip_stride: usize,
    data: &[f64],
    stride: usize,
    n: usize,
    p: usize,
    d: usize,
) {
    let full_strips = n / MR;
    let tail_rem = n % MR;
    for t in 0..d {
        let row = &data[(p + t) * stride..(p + t) * stride + n];
        let (chunks, rem) = row.as_chunks::<MR>();
        for (s, src) in chunks.iter().enumerate().take(full_strips) {
            let (s4, _) = src.as_chunks::<4>();
            let dst = &mut pack_a[s * strip_stride + t];
            let (d4, _) = dst.as_chunks_mut::<4>();
            storeu_pd4(&mut d4[0], loadu_pd4(&s4[0]));
            storeu_pd4(&mut d4[1], loadu_pd4(&s4[1]));
        }
        if tail_rem != 0 {
            let dst = &mut pack_a[full_strips * strip_stride + t];
            dst[..tail_rem].copy_from_slice(rem);
            dst[tail_rem..].fill(0.0);
        }
    }
}

/// Extract one `NR = 6`-wide micro-strip for columns `j..j + NR` from L1d/L2-hot `pack_a`
/// (never re-reading `X`, eliminating input-stride conflicts) and fuse optional sample weights.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn pack_row_gram_b(
    b_strip: &mut [[f64; NR]],
    pack_a: &[[f64; MR]],
    strip_stride: usize,
    n_strips: usize,
    j: usize,
    d: usize,
    weights: Option<&[f64]>,
) {
    let s0 = j / MR;
    let off = j % MR;
    let pa0 = &pack_a[s0 * strip_stride..s0 * strip_stride + d];
    let pa1 =
        (s0 + 1 < n_strips).then(|| &pack_a[(s0 + 1) * strip_stride..(s0 + 1) * strip_stride + d]);
    let dst = &mut b_strip[..d];
    match off {
        0 => {
            for (out, src) in dst.iter_mut().zip(pa0) {
                *out = [src[0], src[1], src[2], src[3], src[4], src[5]];
            }
        }
        2 => {
            for (out, src) in dst.iter_mut().zip(pa0) {
                *out = [src[2], src[3], src[4], src[5], src[6], src[7]];
            }
        }
        4 => {
            if let Some(pa1) = pa1 {
                for ((out, s0v), s1v) in dst.iter_mut().zip(pa0).zip(pa1) {
                    *out = [s0v[4], s0v[5], s0v[6], s0v[7], s1v[0], s1v[1]];
                }
            } else {
                for (out, s0v) in dst.iter_mut().zip(pa0) {
                    *out = [s0v[4], s0v[5], s0v[6], s0v[7], 0.0, 0.0];
                }
            }
        }
        _ => {
            if let Some(pa1) = pa1 {
                for ((out, s0v), s1v) in dst.iter_mut().zip(pa0).zip(pa1) {
                    *out = [s0v[6], s0v[7], s1v[0], s1v[1], s1v[2], s1v[3]];
                }
            } else {
                for (out, s0v) in dst.iter_mut().zip(pa0) {
                    *out = [s0v[6], s0v[7], 0.0, 0.0, 0.0, 0.0];
                }
            }
        }
    }
    if let Some(w) = weights {
        for (out, &wt) in dst.iter_mut().zip(&w[..d]) {
            let w4 = _mm256_set1_pd(wt);
            let (d4, d2) = out.split_at_mut(4);
            let d4_arr = &mut d4.as_chunks_mut::<4>().0[0];
            let cur = loadu_pd4(d4_arr);
            storeu_pd4(d4_arr, _mm256_mul_pd(cur, w4));
            d2[0] *= wt;
            d2[1] *= wt;
        }
    }
}

/// Independent of thread count. Each part owns one padded `n_pad x n` column-major partial
/// Gram matrix (`n_pad = n.next_multiple_of(MR)`) and streams `ROW_GRAM_DEPTH` contiguous
/// samples at a time through the 16-YMM `8 x 6` outer-product microkernel.
#[target_feature(enable = "avx2,fma")]
fn gram_col_part(
    _features: &GramAvx2,
    c: &mut [f64],
    pack_a: &mut [[f64; MR]],
    a_src: (&[f64], usize),
    n: usize,
    samples: std::ops::Range<usize>,
    weights: Option<&[f64]>,
) {
    use super::x86_avx2::accumulate_8x6_packed;
    use std::arch::x86_64::_mm256_add_pd;

    let (data, stride) = a_src;
    c.fill(0.0);
    let n_strips = n.div_ceil(MR);
    let c_vecs = c.as_chunks_mut::<MR>().0;
    let mut b_strip = [[0.0_f64; NR]; ROW_GRAM_DEPTH];

    let end = samples.end;
    for p in samples.step_by(ROW_GRAM_DEPTH) {
        let d = (end - p).min(ROW_GRAM_DEPTH);
        let strip_stride = d | 1;
        pack_row_gram_a(pack_a, strip_stride, data, stride, n, p, d);
        let w = weights.map(|w| &w[p..p + d]);

        for j in (0..n).step_by(NR) {
            let nr = (n - j).min(NR);
            pack_row_gram_b(&mut b_strip, pack_a, strip_stride, n_strips, j, d, w);
            let pb = b_strip[..d].as_flattened();
            for s_i in (j / MR)..n_strips {
                let pa = pack_a[s_i * strip_stride..s_i * strip_stride + d].as_flattened();
                let acc = accumulate_8x6_packed(Acc8x6::zero(), pa, pb);
                let cols = acc.col_pairs();
                for (dj, &(top, bot)) in cols.iter().enumerate().take(nr) {
                    let dst = &mut c_vecs[(j + dj) * n_strips + s_i];
                    let (d4, _) = dst.as_chunks_mut::<4>();
                    let prev0 = loadu_pd4(&d4[0]);
                    let prev1 = loadu_pd4(&d4[1]);
                    storeu_pd4(&mut d4[0], _mm256_add_pd(prev0, top));
                    storeu_pd4(&mut d4[1], _mm256_add_pd(prev1, bot));
                }
            }
        }
    }
}

/// Verify lower-triangle finiteness before any output write, then mirror bitwise symmetrically.
fn commit_padded_gram(sum: &[f64], n: usize, n_pad: usize, out: &mut MatMut<'_, f64>) -> bool {
    for j in 0..n {
        let col = &sum[j * n_pad..j * n_pad + n];
        if !col[j..n].iter().all(|v| v.is_finite()) {
            return false;
        }
    }
    for j in 0..n {
        let col = &sum[j * n_pad..j * n_pad + n];
        for (i, &v) in col.iter().enumerate().skip(j) {
            out[(i, j)] = v;
            out[(j, i)] = v;
        }
    }
    true
}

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

    /// Monotone upper bound (in `f64` elements) on scratch required by `try_gram` for any
    /// subproblem with `n' <= n` features and `k' <= k` samples under `par`.
    pub(super) fn scratch_elems(n: usize, k: usize, par: Par) -> usize {
        if n == 0 || k == 0 {
            return 0;
        }
        let tall_row = if k >= GRAM_DEPTH * GRAM_PARTS {
            let n_tall = n.min(64);
            GRAM_PARTS * n_tall * n_tall
        } else {
            0
        };
        let col_major = if k < GRAM_PARTS * ROW_GRAM_DEPTH {
            0
        } else {
            let p_eff = n.min(ROW_GRAM_MAX_N).min((k / GRAM_PARTS / MR) * MR);
            if p_eff == 0 {
                0
            } else {
                let n_pad = p_eff.next_multiple_of(MR);
                let (c_elems, pack_elems) = (n_pad * p_eff, n_pad * (ROW_GRAM_DEPTH | 1));
                #[cfg(feature = "rayon")]
                let workers =
                    super::packing_par::resolve_blis_par_slabs(p_eff, p_eff, k, true, par, k);
                #[cfg(not(feature = "rayon"))]
                let workers = {
                    let _ = par;
                    1
                };
                let active = workers.min(GRAM_PARTS);
                if active <= 1 {
                    2 * c_elems + pack_elems
                } else {
                    GRAM_PARTS * c_elems + active * pack_elems
                }
            }
        };
        tall_row.max(col_major)
    }

    /// Full replacement XᵀX or XᵀWX using A = Xᵀ. Dimensions, weights and
    /// finite inputs have already been checked by the public entry point.
    pub(super) fn try_gram(
        &self,
        mut out: MatMut<'_, f64>,
        a: MatRef<'_, f64>,
        weights: Option<&[f64]>,
        par: Par,
        ws: &mut dyn crate::blas3::PackingScratch,
    ) -> linearspan_core::Result<bool> {
        let (n, k) = a.shape();
        if n == 0 || k == 0 {
            return Ok(false);
        }
        if let Some((data, stride)) = a.try_strided_col_major() {
            return self.try_gram_col_major(out, (data, stride), (n, k), weights, par, ws);
        }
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
        let workers = super::packing_par::resolve_blis_par_slabs(
            n,
            n,
            k,
            true,
            par,
            if tall { k } else { n },
        );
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
            super::packing_par::mirror_lower_to_upper(&mut out);
            return Ok(true);
        }
        // Bounded by 64 * 64 * 8 doubles. Since n is a multiple of four,
        // every disjoint part starts on a 64-byte boundary.
        let needed = GRAM_PARTS * n * n;
        let frame = ws.packing_frame(needed)?;
        if frame.remaining_bytes() < Workspace::bytes_for::<f64>(needed)? {
            return Ok(false);
        }
        let (partials, _) = frame.try_alloc::<f64>(needed)?;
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

    /// Sample-partitioned tall-skinny Gram for row-major `X` (`A = Xᵀ` is strided column-major).
    /// Handles arbitrary widths `1 <= n <= ROW_GRAM_MAX_N` with `0`-ULP `1T == NT` determinism,
    /// `O(1)`-in-`k` reusable workspace, and zero input-stride aliasing.
    fn try_gram_col_major(
        &self,
        mut out: MatMut<'_, f64>,
        a_src: (&[f64], usize),
        shape: (usize, usize),
        weights: Option<&[f64]>,
        par: Par,
        ws: &mut dyn crate::blas3::PackingScratch,
    ) -> linearspan_core::Result<bool> {
        let (n, k) = shape;
        let n_pad = n.next_multiple_of(MR);
        let min_k = (GRAM_PARTS * ROW_GRAM_DEPTH).max(GRAM_PARTS * n_pad);
        if n > ROW_GRAM_MAX_N || k < min_k {
            return Ok(false);
        }
        #[cfg(feature = "rayon")]
        let workers = super::packing_par::resolve_blis_par_slabs(n, n, k, true, par, k);
        #[cfg(not(feature = "rayon"))]
        let workers = {
            let _ = par;
            1
        };

        let c_elems = n_pad * n;
        let pack_elems = n_pad * (ROW_GRAM_DEPTH | 1);
        let blocks = k.div_ceil(ROW_GRAM_DEPTH);
        let part_range = |t: usize| {
            let begin = (blocks * t / GRAM_PARTS * ROW_GRAM_DEPTH).min(k);
            let end = (blocks * (t + 1) / GRAM_PARTS * ROW_GRAM_DEPTH).min(k);
            begin..end
        };

        let active = workers.min(GRAM_PARTS);
        if active <= 1 {
            let needed = 2 * c_elems + pack_elems;
            let frame = ws.packing_frame(needed)?;
            if frame.remaining_bytes() < Workspace::bytes_for::<f64>(needed)? {
                return Ok(false);
            }
            let (scratch, _) = frame.try_alloc::<f64>(needed)?;
            let (sum, rest) = scratch.split_at_mut(c_elems);
            let (part_buf, pack_raw) = rest.split_at_mut(c_elems);
            let pack_a = pack_raw.as_chunks_mut::<MR>().0;
            // SAFETY: Self proves AVX2+FMA. `sum` and `pack_a` are exclusive slices
            // disjoint from each other and from the shared validated input. Every access
            // inside `gram_col_part` uses bounds-checked slices and unaligned vector loads/stores.
            unsafe { gram_col_part(self, sum, pack_a, a_src, n, part_range(0), weights) };
            for t in 1..GRAM_PARTS {
                // SAFETY: Self proves AVX2+FMA. `part_buf` and `pack_a` are exclusive slices
                // disjoint from each other and from the shared validated input.
                unsafe { gram_col_part(self, part_buf, pack_a, a_src, n, part_range(t), weights) };
                for (acc, &v) in sum.iter_mut().zip(part_buf.iter()) {
                    *acc += v;
                }
            }
            return Ok(commit_padded_gram(sum, n, n_pad, &mut out));
        }

        let needed = GRAM_PARTS * c_elems + active * pack_elems;
        let frame = ws.packing_frame(needed)?;
        if frame.remaining_bytes() < Workspace::bytes_for::<f64>(needed)? {
            return Ok(false);
        }
        let (scratch, _) = frame.try_alloc::<f64>(needed)?;
        let (partials, pack_all) = scratch.split_at_mut(GRAM_PARTS * c_elems);
        let queue = std::sync::Mutex::new(partials.chunks_exact_mut(c_elems).enumerate());
        let scratch_pool = std::sync::Mutex::new(pack_all.chunks_exact_mut(pack_elems));
        linearspan_core::execute_chunks(Par::Threads(active), active, 1, |_, _| {
            let Some(pack_raw) = scratch_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .next()
            else {
                return;
            };
            let pack_a = pack_raw.as_chunks_mut::<MR>().0;
            loop {
                let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                let Some((t, dst)) = next else { break };
                // SAFETY: Self proves AVX2+FMA. `dst` and `pack_a` are exclusive slices
                // disjoint from each other and from the shared validated input. Every access
                // inside `gram_col_part` uses bounds-checked slices and unaligned vector loads/stores.
                unsafe { gram_col_part(self, dst, pack_a, a_src, n, part_range(t), weights) };
            }
        });

        let (sum, rest) = partials.split_at_mut(c_elems);
        for chunk in rest.chunks_exact(c_elems) {
            for (acc, &v) in sum.iter_mut().zip(chunk) {
                *acc += v;
            }
        }
        Ok(commit_padded_gram(sum, n, n_pad, &mut out))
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

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn overwrite_strips<
    const WIDTH: usize,
    const PACKED: bool,
    const ENDS: bool,
    const SINGLE: bool,
>(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    panel: StripPanel,
    first: bool,
) {
    let (rows, depth, ldc) = (panel.rows, panel.depth, panel.ldc);
    let a = a.as_chunks::<4>().0;
    let c = c.as_chunks_mut::<4>().0;
    debug_assert!(!ENDS || (first && rows == 16 && !PACKED));
    let step = panel.lda / 4;
    let cols: [&[f64]; WIDTH] = std::array::from_fn(|j| &b[j * panel.ldb..j * panel.ldb + depth]);
    let zero = _mm256_setzero_pd();
    for strip in 0..rows / 16 {
        let i = 4 * strip;
        let data = &a[if PACKED { i * depth } else { i }..];
        let mut acc = [[zero; 4]; WIDTH];
        for p in 0..depth {
            let v = cols.map(|col| _mm256_set1_pd(col[p]));
            for r in 0..4 {
                let x = if PACKED {
                    let half = &data.as_chunks::<2>().0[r / 2 * depth..][..depth];
                    loadu_pd4(&half[p][r % 2])
                } else if ENDS {
                    let vals = data[p * step..p * step + 4].as_flattened();
                    if r == 0 {
                        let tail = &data[p * step + ldc / 4 - 1];
                        let head = _mm256_castpd128_pd256(loadu_pd2(&vals.as_chunks::<2>().0[0]));
                        _mm256_insertf128_pd::<1>(head, loadu_pd2(&tail.as_chunks::<2>().0[1]))
                    } else {
                        loadu_pd4(&vals[2..14].as_chunks::<4>().0[r - 1])
                    }
                } else {
                    loadu_pd4(&data[p * step + r])
                };
                for j in 0..WIDTH {
                    acc[j][r] = _mm256_fmadd_pd(x, v[j], acc[j][r]);
                }
            }
        }
        for (j, result) in acc.iter().enumerate() {
            if ENDS {
                let col = &mut c[j * (ldc / 4)..(j + 1) * (ldc / 4)];
                let flat = col.as_flattened_mut();
                let pairs = flat.as_chunks_mut::<2>().0;
                storeu_pd2(&mut pairs[0], _mm256_castpd256_pd128(result[0]));
                let tail = _mm256_extractf128_pd::<1>(result[0]);
                storeu_pd2(&mut pairs[ldc / 2 - 1], tail);
                let middle = flat[2..14].as_chunks_mut::<4>().0;
                for (dst, &val) in middle.iter_mut().zip(&result[1..]) {
                    storeu_pd4(dst, val);
                }
                continue;
            }
            let dst = j * (ldc / 16) + strip;
            for (slot, &value) in c.as_chunks_mut::<4>().0[dst].iter_mut().zip(result) {
                let y = if SINGLE || first {
                    value
                } else {
                    _mm256_fmadd_pd(_mm256_set1_pd(1.), value, loadu_pd4(slot))
                };
                storeu_pd4(slot, y);
            }
        }
    }
}

macro_rules! rank1_update_8x4_sym {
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
    let right_at = RightPanel::RowMajor {
        data: a_data,
        ldb: lda,
        row0: 0,
        col0: 0,
    };

    let mut jr = 0_usize;
    while jr + 4 <= n {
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

        let rem = n - (jr + 4);
        if rem > 0 {
            let rr = shift_right_panel(right_at, jr);
            let mut ir = jr + 4;
            while ir < n {
                let mr_tile = (n - ir).min(MR);
                let lp = LeftPanel::ColMajor {
                    data: a_data,
                    lda,
                    row0: ir,
                    col0: 0,
                };
                if !gemm_tile_colmajor_avx2(c, ir, jr, mr_tile, 4, k, lp, rr, alpha, beta, true) {
                    return false;
                }
                ir += MR;
            }
        }
        jr += 4;
    }

    while jr < n {
        let rr = shift_right_panel(right_at, jr);
        let mut ir = jr;
        while ir < n {
            let mr_tile = (n - ir).min(MR);
            let lp = LeftPanel::ColMajor {
                data: a_data,
                lda,
                row0: ir,
                col0: 0,
            };
            if !gemm_tile_colmajor_avx2(c, ir, jr, mr_tile, 1, k, lp, rr, alpha, beta, true) {
                return false;
            }
            ir += MR;
        }
        jr += 1;
    }
    true
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn checked_symmetric(dst: &mut [f64], a: MatRef<'_, f64>, panels: bool) -> bool {
    if !panels {
        return checked_compact(dst, a.as_storage_slice(), a.nrows(), a.ncols());
    }
    if a.row_stride() == 1 {
        gram_rows::<1>(dst, a.transpose())
    } else {
        gram_rows::<2>(dst, a.transpose())
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn ordinary_rows<const S: usize>(data: &[f64], stride: usize, n: usize) -> bool {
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
        rank1_update_8x4_sym!(acc, a, v[0], v[S], v[2 * S], v[3 * S]);
        if DIAG {
            let low = loadu_pd4(&a.as_chunks::<4>().0[1]);
            for l in 0..4 {
                bottom[l] = _mm256_fmadd_pd(low, _mm256_set1_pd(a[l + 4]), bottom[l]);
            }
        }
    }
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

#[target_feature(enable = "avx2,fma")]
fn gram_rows<const S: usize>(out: &mut [f64], x: MatRef<'_, f64>) -> bool {
    let (k, n) = x.shape();
    let stride = x.row_stride();
    let data = x.as_storage_slice();
    if !ordinary_rows::<S>(data, stride, n) {
        return false;
    }
    out.fill(0.0);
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
    if !finite_strips([a]) {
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
        let mut acc = [[z; 2]; 4];
        let mut bottom = [z; 4];
        for p in 0..k {
            let v = &a[p * rows + j];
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
        for i in j + 1..rows {
            for h in [0, 4] {
                let mut acc = [[z; 2]; 4];
                for p in 0..k {
                    let v = &a[p * rows + j];
                    rank1_update_8x4_sym!(acc, a[p * rows + i], v[h], v[h + 1], v[h + 2], v[h + 3]);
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
pub(super) fn checked_symmetric_row(c: &mut [f64], a: &[f64], m: usize, k: usize) -> bool {
    if a.len() <= 256 {
        stage_symmetric::<256>(c, a, m, k)
    } else if a.len() <= 1024 {
        stage_symmetric::<1024>(c, a, m, k)
    } else {
        stage_symmetric::<{ DIRECT_SMALL_DIM_MAX * DIRECT_SMALL_K_MAX }>(c, a, m, k)
    }
}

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

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn accum_8x6_cols_step1<const P: bool>(a: &[[f64; MR]], b: &[&[f64]; NR]) -> Acc8x6 {
    let kc = b[0].len();
    let a_s = &a[..kc];
    let (b0, b1, b2, b3, b4, b5) = (
        &b[0][..kc],
        &b[1][..kc],
        &b[2][..kc],
        &b[3][..kc],
        &b[4][..kc],
        &b[5][..kc],
    );
    let mut acc = Acc8x6::zero();
    let mut p = 0_usize;
    while p + 2 <= kc {
        rank1_update_8x6!(acc, a_s[p], [b0[p], b1[p], b2[p], b3[p], b4[p], b5[p]], P);
        let p1 = p + 1;
        rank1_update_8x6!(
            acc,
            a_s[p1],
            [b0[p1], b1[p1], b2[p1], b3[p1], b4[p1], b5[p1]],
            P
        );
        p += 2;
    }
    if p < kc {
        rank1_update_8x6!(acc, a_s[p], [b0[p], b1[p], b2[p], b3[p], b4[p], b5[p]], P);
    }
    acc
}

#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn accum_8x6_cols_strided<const P: bool>(a: &[[f64; MR]], step: usize, b: &[&[f64]; NR]) -> Acc8x6 {
    let kc = b[0].len();
    let mut acc = Acc8x6::zero();
    if kc == 0 {
        return acc;
    }
    let a_s = &a[..(kc - 1) * step + 1];
    let (b0, b1, b2, b3, b4, b5) = (
        &b[0][..kc],
        &b[1][..kc],
        &b[2][..kc],
        &b[3][..kc],
        &b[4][..kc],
        &b[5][..kc],
    );
    let mut a_idx = 0_usize;
    let mut p = 0_usize;
    while p + 2 <= kc {
        rank1_update_8x6!(
            acc,
            a_s[a_idx],
            [b0[p], b1[p], b2[p], b3[p], b4[p], b5[p]],
            P
        );
        let p1 = p + 1;
        rank1_update_8x6!(
            acc,
            a_s[a_idx + step],
            [b0[p1], b1[p1], b2[p1], b3[p1], b4[p1], b5[p1]],
            P
        );
        a_idx += 2 * step;
        p += 2;
    }
    if p < kc {
        rank1_update_8x6!(
            acc,
            a_s[a_idx],
            [b0[p], b1[p], b2[p], b3[p], b4[p], b5[p]],
            P
        );
    }
    acc
}

/// Six unit-stride B columns (`#[inline(never)]` kernels keep GPR usage `<= 10`, preventing spills).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn accumulate_8x6_columns<const P: bool>(
    a: &[[f64; MR]],
    step: usize,
    b: [&[f64]; NR],
) -> Acc8x6 {
    if step == 1 {
        accum_8x6_cols_step1::<P>(a, &b)
    } else {
        accum_8x6_cols_strided::<P>(a, step, &b)
    }
}

/// The caller checks a square factor, matching RHS width, and every
/// diagonal. Report the complete rectangle, leaving either fringe to the
/// same scalar recurrence as on machines without AVX2.
pub(crate) fn try_trsm_panel(l: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    if b.nrows() < MR
        || b.ncols() < NR
        || !b.is_col_major()
        || b.ncols() > super::TRSM_PANEL_MAX
        || !has_avx2_fma()
    {
        return Ok((0, 0));
    }
    // SAFETY: AVX2 and FMA are checked above. Checked matrix splits
    // separate prior columns from each exclusive output tile. Unaligned
    // loads and stores take only bounded, initialized array references.
    unsafe { trsm_panel_avx2(l, b) }
}

/// For X L^T = B, update six columns together using each eight-row
/// strip of X once. Finish the small triangular solve in registers.
/// Each lane subtracts products in increasing index order and divides
/// by the original diagonal, including for subnormal pivots.
#[target_feature(enable = "avx2,fma")]
fn trsm_panel_avx2(l: MatRef<'_, f64>, mut b: MatMut<'_, f64>) -> Result<(usize, usize)> {
    use std::arch::x86_64::_mm256_div_pd;
    let full = b.ncols() / NR * NR;
    let rows = b.nrows() / MR * MR;
    let mut coeffs = [[0.; NR]; super::TRSM_PANEL_MAX];
    for j in (0..full).step_by(NR) {
        // Store -L for the FMA updates. Only the lower triangle is read.
        for (p, line) in coeffs[..j + NR].iter_mut().enumerate() {
            for (r, v) in line.iter_mut().enumerate().skip(p.saturating_sub(j)) {
                *v = -l[(j + r, p)];
            }
        }
        let (prior, mut rhs) = b.reborrow_mut().split_at_col_mut(j)?;
        let ld = prior.col_stride();
        let x = prior.as_ref().as_storage_slice();
        for i in (0..rows).step_by(MR) {
            let cols = rhs.col_slices_6_mut(i, 0, MR).ok_or_else(|| {
                linearspan_core::Error::InvalidInput {
                    detail: "expected six contiguous TRSM column strips".to_owned(),
                }
            })?;
            let mut a = Acc8x6::zero();
            macro_rules! load {
                ($u:ident, $v:ident, $col:literal) => {{
                    let c = cols[$col].as_chunks::<4>().0;
                    a.$u = loadu_pd4(&c[0]);
                    a.$v = loadu_pd4(&c[1]);
                }};
            }
            load!(c00, c10, 0);
            load!(c01, c11, 1);
            load!(c02, c12, 2);
            load!(c03, c13, 3);
            load!(c04, c14, 4);
            load!(c05, c15, 5);
            for (p, line) in coeffs[..j].iter().enumerate() {
                let base = i + p * ld;
                rank1_update_8x6!(a, x[base..base + MR], line);
            }
            // Divide and commit one column, then apply it to every later
            // column in this tile before solving the next one.
            macro_rules! solve {
                ($u:ident, $v:ident, $col:literal $(, ($tu:ident, $tv:ident, $r:literal))*) => {{
                    let d = _mm256_set1_pd(-coeffs[j + $col][$col]);
                    let lo = _mm256_div_pd(a.$u, d);
                    let hi = _mm256_div_pd(a.$v, d);
                    let c = cols[$col].as_chunks_mut::<4>().0;
                    storeu_pd4(&mut c[0], lo);
                    storeu_pd4(&mut c[1], hi);
                    $(
                        let t = _mm256_set1_pd(coeffs[j + $col][$r]);
                        a.$tu = _mm256_fmadd_pd(lo, t, a.$tu);
                        a.$tv = _mm256_fmadd_pd(hi, t, a.$tv);
                    )*
                }};
            }
            solve!(
                c00,
                c10,
                0,
                (c01, c11, 1),
                (c02, c12, 2),
                (c03, c13, 3),
                (c04, c14, 4),
                (c05, c15, 5)
            );
            solve!(
                c01,
                c11,
                1,
                (c02, c12, 2),
                (c03, c13, 3),
                (c04, c14, 4),
                (c05, c15, 5)
            );
            solve!(c02, c12, 2, (c03, c13, 3), (c04, c14, 4), (c05, c15, 5));
            solve!(c03, c13, 3, (c04, c14, 4), (c05, c15, 5));
            solve!(c04, c14, 4, (c05, c15, 5));
            solve!(c05, c15, 5);
        }
    }
    Ok((rows, full))
}

#[cfg(test)]
mod tests {
    use crate::blas3::{gemm_scalar_into, syrk_lower_into, syrk_lower_scalar_into};
    use crate::simd::{
        gemm_dispatch, packing::DIRECT_SMALL_K_MAX, x86_avx2::has_avx2_fma,
        x86_avx2_small::try_overwrite,
    };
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
                1 => f64::from_bits(crate::products::FIRST),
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
        // Overflow must reach the checked fallback even for aligned rows.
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
        .unwrap_err();
        assert_eq!(out, Mat::zeros(m, n));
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
                try_overwrite(0., &mut c.as_mut(), 1., a.as_ref(), Some(b.as_ref()))
            };
            // Wide inputs require exact products even when A is zero.
            assert!(!run(&mut c, &a, &b));
            assert!(c.as_ref().as_storage_slice().iter().all(|&x| x == -1.));
            crate::gemm_into(
                0.,
                c.as_mut(),
                1.,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut Workspace::new(),
            )
            .unwrap();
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
                try_overwrite(0., &mut c.as_mut(), 1., a.as_ref(), Some(b.as_ref()))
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
            assert!(!run(&mut c, &a, &b));
            assert_eq!(c, before);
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
                    if rhs.is_some() {
                        assert!(!try_overwrite(-0., &mut c, 1., a, rhs));
                        assert!(c.as_ref().as_storage_slice().iter().all(|x| x.is_nan()));
                        continue;
                    }
                    assert!(try_overwrite(-0., &mut c, 1., a, rhs));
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
                assert!(try_overwrite(0., &mut c.as_mut(), 1., x.transpose(), None));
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
                        try_overwrite(0., &mut c.as_mut(), 1., x.transpose(), None)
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

    #[test]
    fn row_major_tall_gram_matches_scalar_oracle_bits_on_padded_tails_and_extremes() {
        use super::{GRAM_PARTS, ROW_GRAM_DEPTH};
        let Some(gram) = super::GramAvx2::detect() else {
            return;
        };
        let mut ws = Workspace::new();
        let widths: &[usize] = if cfg!(miri) {
            &[1, 5, 9, 15, 16]
        } else {
            &[1, 5, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65]
        };
        for &n in widths {
            let n_pad = n.next_multiple_of(super::MR);
            let k = (GRAM_PARTS * ROW_GRAM_DEPTH).max(GRAM_PARTS * n_pad) + 19;
            let stride = n + 3;
            let mut raw = vec![f64::NAN; 1 + k * stride];
            for t in 0..k {
                for j in 0..n {
                    raw[1 + t * stride + j] = ((j * 19 + t * 17) % 31) as f64 / 13.0 - 1.0;
                }
            }
            raw[1] = f64::from_bits(1);
            if n > 1 {
                raw[1 + stride + 1] = -0.0;
            }
            if n > 3 {
                raw[1 + 2 * stride + 2] = 1e130;
                raw[1 + 2 * stride + 3] = 1e-130;
            }
            let x = MatRef::from_strided_slice(&raw[1..], k, n, stride, 1).unwrap();
            let a = x.transpose();
            let w: Vec<f64> = (0..k).map(|t| (t % 11) as f64 / 5.0 - 1.0).collect();

            for weights in [None, Some(w.as_slice())] {
                let mut got_cm = Mat::from_fn(n, n, |_, _| f64::NAN);
                let mut got_rm = Mat::from_fn_row_major(n, n, |_, _| f64::NAN);
                assert!(
                    gram.try_gram(got_cm.as_mut(), a, weights, Par::Seq, &mut ws)
                        .unwrap(),
                    "expected row-major tall gram to handle n={n}, k={k}"
                );
                assert!(
                    gram.try_gram(got_rm.as_mut(), a, weights, Par::Seq, &mut ws)
                        .unwrap()
                );

                let blocks = k.div_ceil(ROW_GRAM_DEPTH);
                for j in 0..n {
                    for i in j..n {
                        let mut expected = 0.0_f64;
                        for part in 0..GRAM_PARTS {
                            let begin = (blocks * part / GRAM_PARTS * ROW_GRAM_DEPTH).min(k);
                            let end = (blocks * (part + 1) / GRAM_PARTS * ROW_GRAM_DEPTH).min(k);
                            let mut local = 0.0_f64;
                            for p in (begin..end).step_by(ROW_GRAM_DEPTH) {
                                let d = (end - p).min(ROW_GRAM_DEPTH);
                                let mut block = 0.0_f64;
                                for t in p..p + d {
                                    let right = weights.map_or(a[(j, t)], |w| w[t] * a[(j, t)]);
                                    block = a[(i, t)].mul_add(right, block);
                                }
                                local += block;
                            }
                            if part == 0 {
                                expected = local;
                            } else {
                                expected += local;
                            }
                        }
                        assert_eq!(got_cm[(i, j)].to_bits(), expected.to_bits());
                        assert_eq!(got_cm[(j, i)].to_bits(), expected.to_bits());
                        assert_eq!(got_rm[(i, j)].to_bits(), expected.to_bits());
                        assert_eq!(got_rm[(j, i)].to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn row_major_tall_gram_cancelling_weights_fail_closed_without_writing() {
        let Some(gram) = super::GramAvx2::detect() else {
            return;
        };
        let n = 5;
        let k = super::GRAM_PARTS * super::ROW_GRAM_DEPTH;
        let x = Mat::from_fn_row_major(k, n, |_, _| 1.0);
        let w: Vec<f64> = (0..k)
            .map(|t| {
                if (t / 2) % 2 == 0 {
                    f64::MAX
                } else {
                    -f64::MAX
                }
            })
            .collect();
        let mut c = Mat::from_fn(n, n, |_, _| 77.0);
        let mut ws = Workspace::new();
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
        assert!(c.as_ref().as_storage_slice().iter().all(|&v| v == 77.0));
        crate::gram_xtwx_into(c.as_mut(), x.as_ref(), &w, Par::Seq, &mut ws).unwrap();
        assert!(c.as_ref().as_storage_slice().iter().all(|&v| v == 0.0));
    }

    #[cfg(all(feature = "rayon", not(miri)))]
    #[test]
    fn row_major_tall_gram_neighboring_widths_are_symmetric_deterministic_and_zero_realloc() {
        let Some(gram) = super::GramAvx2::detect() else {
            return;
        };
        let k = 2_051;
        let w: Vec<f64> = (0..k).map(|t| (t % 13) as f64 / 6.0 - 1.0).collect();
        let mut ws = Workspace::new();
        for &n in &[15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 128] {
            let x_rm =
                Mat::from_fn_row_major(k, n, |t, i| ((i * 37 + t * 19) % 127) as f64 / 65.0 - 1.0);
            for weighted in [false, true] {
                let weights = weighted.then_some(w.as_slice());
                let mut seq = Mat::from_fn(n, n, |_, _| f64::NAN);
                assert!(
                    gram.try_gram(
                        seq.as_mut(),
                        x_rm.as_ref().transpose(),
                        weights,
                        Par::Seq,
                        &mut ws
                    )
                    .unwrap()
                );
                for i in 0..n {
                    for j in i + 1..n {
                        assert_eq!(seq[(i, j)].to_bits(), seq[(j, i)].to_bits());
                    }
                }
                for par in [
                    Par::Auto,
                    Par::Threads(1),
                    Par::Threads(2),
                    Par::Threads(4),
                    Par::Threads(8),
                ] {
                    let mut got = Mat::from_fn(n, n, |_, _| f64::NAN);
                    assert!(
                        gram.try_gram(
                            got.as_mut(),
                            x_rm.as_ref().transpose(),
                            weights,
                            par,
                            &mut ws
                        )
                        .unwrap()
                    );
                    assert_same_bits(
                        got.as_ref().as_storage_slice(),
                        seq.as_ref().as_storage_slice(),
                    );
                }
                // Warmed workspace must not grow on repeated 4T calls.
                let cap_before = ws.capacity_bytes();
                let mut reuse = Mat::zeros(n, n);
                if weighted {
                    crate::gram_xtwx_into(
                        reuse.as_mut(),
                        x_rm.as_ref(),
                        &w,
                        Par::Threads(4),
                        &mut ws,
                    )
                    .unwrap();
                } else {
                    crate::gram_xtx_into(reuse.as_mut(), x_rm.as_ref(), Par::Threads(4), &mut ws)
                        .unwrap();
                }
                assert_eq!(ws.capacity_bytes(), cap_before);
            }
        }
    }
}
