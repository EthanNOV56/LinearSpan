# ADR-003: Pure-Rust PocketFFT-Style `linearspan-fft` L1 Sibling Crate

- **Status:** Accepted
- **Date:** 2026-12-27
- **Deciders:** LinearSpan Architecture Review
- **Related:** [ADR-001](ADR-001-four-layer-pure-rust-architecture.md)

## Context

Downstream scientific computing workloads (`statoxide` spectral/time-series estimators,
`alfa.rs` structured covariance and circulant operators, and LinearSpan Phase-2 structured
solvers) require fast, deterministic, zero-allocation 1D and batched `FFT`, `IFFT`, `RFFT`,
`IRFFT`, and `DCT-II` / `DCT-III` / `IDCT-II` transforms in pure Rust with zero external
dependencies.

Specifically, Phase-2 roadmap solvers need FFT/DCT primitives across L2 solver crates:

- **Track 4 (Structured matrices):** Circulant, Toeplitz, Hankel, BTTB, BCCB operators and
  Strang/Chan circulant PCG preconditioners in `linearspan-dense` and `linearspan-sparse`,
  using `{2, 3, 5}`-smooth lengths (`next_smooth_len(m + n - 1)`) to avoid `2x` power-of-2
  padding waste.
- **Track 9 (Randomized sketching):** Subsampled Randomized Hadamard/Cosine Transforms (SRHT
  / orthogonal batched `DCT-II`) in `linearspan-dense` requiring $O(m d \log m)$ zero-allocation
  batched transforms with `0`-ULP `1T == NT` reproducibility.
- **Multi-dimensional transforms (Phase-2 2D/3D FFT & RFFT):** Composable directly on top of
  batched 1D transforms using zero-copy `MatRef::transpose` / `MatMut::transpose_mut` views.

Placing the FFT engine inside `linearspan-blas` would couple FFT-only consumers to ~20k LOC
of dense BLIS GEMM/SYRK/TRSM codegen, while placing it at L2 (`solver`) would violate the
independent-sibling invariant when both `linearspan-dense` and `linearspan-sparse` depend on
spectral operators.

## Decisions

1. **L1 Sibling Crate (`linearspan-fft -> linearspan-core` only):**
   - Create `crates/linearspan-fft` at **Tier 1 (`tier = "blas"`, rank `1`)** as a mutually
     independent sibling of `linearspan-blas` (`independent_siblings = [["linearspan-blas",
     "linearspan-fft"], ["linearspan-dense", "linearspan-sparse"]]`).
   - `linearspan-fft` depends **only** on `linearspan-core` (zero external dependencies, zero
     `build.rs`, Edition `2024`, MSRV `1.89`, `MIT OR Apache-2.0`).
   - `linearspan-blas` and `linearspan-fft` compile in parallel, and L2 solver crates
     (`linearspan-dense`, `linearspan-sparse`) can depend downward on `linearspan-fft` without
     cycles.
   - Split-complex `8x8` / `4x4` / `2x2` tile transposes needed by Bailey Four-Step live inside
     `linearspan-fft` (~110 LOC), avoiding any dependency on `linearspan-blas` while keeping
     paired `(re, im)` transposes fused.

2. **Default-OFF Umbrella Feature (`linearspan`):**
   - `crates/linearspan-fft` features: `default = ["simd"]`, `simd = []`,
     `rayon = ["linearspan-core/rayon"]`. Disabling default features (`--no-default-features`)
     compiles a 100% pure-safe scalar fallback with `0` `unsafe` blocks compiled.
   - The umbrella crate `crates/linearspan` keeps its default feature set unchanged
     (`default = ["dense", "sparse", "simd"]`) with **`fft` OFF by default**:
     `fft = ["dep:linearspan-fft"]`, forwarding `simd` via `"linearspan-fft?/simd"` and
     `rayon` via `"linearspan-fft?/rayon"`.

3. **Split-Complex SoA Core & `#[repr(C)] Complex64` Interop:**
   - All internal butterflies, Bailey strips, and batched column kernels operate on contiguous
     Split-Complex Structure-of-Arrays `(re: &[f64], im: &[f64])` slices to achieve zero-shuffle
     SIMD vectorization across `AVX-512` (`V = 8`), `AVX2+FMA` (`V = 4`), and `NEON` (`V = 2`).
   - Interleaved `&[Complex64]` / `&mut [Complex64]` APIs are provided alongside split-complex
     and `MatRef`/`MatMut` batched column APIs.
   - `linearspan_core::Complex64` adopts `#[repr(C)]` (16 bytes, 8-byte aligned, zero padding)
     and implements `WorkspaceScalar` for sound zero-copy workspace compatibility without
     pulling `num-complex` or complex matrix generics into `linearspan-core`.

4. **Pure-Rust Algorithmic & Numerical Guarantees:**
   - **Zero-`libm`, `0`-ULP cross-OS twiddles:** Per-index exact `u128`/`i128` octant reduction
     + 106-bit Taylor evaluation (`<= 0.55 ULP` up to $2^{63}$) with exact axes and $45^\circ$
     diagonals, eliminating OS `libm` divergence and recurrence drift.
   - **Mixed-radix Stockham auto-sort (`{2, 3, 4, 5}`):** Zero bit-reversal permutation,
     conjugate-swap backward identity, and exact `f64::mul_add` butterfly formulations ensuring
     `0`-ULP parity across `Scalar`, `AVX2+FMA`, `AVX-512`, and `NEON`.
   - **Arbitrary lengths (`u128` Bluestein Chirp-Z):** Minimal `{2, 3, 5}`-smooth padding
     $M \ge 2N - 1$ with exact `u128` $k^2 \bmod 2N$ chirp angles and pre-scaled impulse
     spectrum $\hat{B}$ (`1/M` folded into plan).
   - **Cache-aware 1-transpose L2-strip Bailey Four-Step:** Runtime CPUID L2 discovery (portable
     256 KiB fallback, zero host hardcoding), $O(\sqrt{N})$ plan storage, and fused strip
     twiddle + L1d-padded tile transpose.
   - **Native `RFFT`/`IRFFT` and Makhoul `DCT-II`/`DCT-III`/`IDCT-II`:** Half-size complex
     packing for even `RFFT`, PocketFFT real half-complex `{3, 5}`-smooth Stockham for odd
     smooth `RFFT`, Hermitian-folded Bluestein for arbitrary odd `RFFT`, and single length-$N$
     Makhoul `DCT-II`/`DCT-III`/`IDCT-II`.
   - **Extreme-scale & fail-closed safety:** Ordinary-scale fast path ($[2^{-900}, 2^{+900}]$)
     with exact power-of-two equilibration (`pow2_exponent` / `scale_by_pow2_exp`) outside that
     band, handling subnormals down to `f64::from_bits(1)` and magnitudes up to `1e308` while
     rejecting `NaN`, `±Inf`, overflow, and total underflow without mutating output buffers.

5. **Quarantined `unsafe`, Miri & Zero-Allocation Contracts:**
   - Crate root `crates/linearspan-fft/src/lib.rs` enforces `#![deny(unsafe_code)]` plus all
     eight workspace strict-lint ratchet rules in [policy.toml](../../../tools/policy/policy.toml).
   - `unsafe` is strictly quarantined to three allowlisted SIMD backend files:
     - `crates/linearspan-fft/src/simd/x86_avx2.rs`
     - `crates/linearspan-fft/src/simd/x86_avx512.rs` (fixed-immediate `vunpcklpd` /
       `vunpckhpd` / `vshuff64x2` only; zero `_mm512_permutexvar_pd` or `_mm512_cvtps_pd`
       so `miri-avx512` passes cleanly)
     - `crates/linearspan-fft/src/simd/aarch64_neon.rs`
   - All hot-path `*_into` and `*_in_place` routines reuse caller-provided 64-byte aligned
     `Workspace` scratch with strictly `0` heap allocations (`CountingAllocator == 0`),
     including parallel `Par::Threads(n)` batched execution via stack-allocated worker slots.

## Phase-2 Composition Seam

- **2D/3D FFT & RFFT:** A 2D complex transform over `(N0, N1)` runs
  `plan_n0.exec_batch_split_into` followed by `plan_n1.exec_batch_split_in_place` on
  `(out_re.transpose_mut(), out_im.transpose_mut())`. `Rfft2dPlan` runs
  `plan_n1.rfft_batch_split_into` on transposed rows followed by
  `plan_n0.exec_batch_split_in_place` on the `N1 / 2 + 1` columns; 3D slabs `(N0, N1, N2)`
  slice contiguous buffers into strided `MatMut` planes with zero copies.
- **Track 4 Circulant / Toeplitz / Hankel / BTTB / BCCB:** Embeds `(m, n)` Toeplitz/Hankel
  operators into `next_smooth_len(m + n - 1)` circulants via `RfftPlan`.
- **Track 9 Randomized Sketching (SRHT / DCT):** Calls
  `DctPlan::dct2_batch_in_place(DctNorm::Ortho, ...)` for deterministic zero-allocation
  orthogonal sketches.

## Consequences

- `arborsum` and default `linearspan` users pay zero compile-time or binary-size cost unless
  they opt into `linearspan-fft` or the `fft` feature.
- `linearspan-fft` provides a pure-Rust, zero-dependency, deterministic, Miri-verified
  spectral engine ready for both standalone callers and Phase-2 L2 structured solvers.
