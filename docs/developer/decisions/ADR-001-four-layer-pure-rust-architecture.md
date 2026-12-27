# ADR-001: Four-Layer Pure-Rust Linear Algebra Architecture

- **Status:** Accepted, with the original release prerequisite superseded
- **Date:** 2026-12-17
- **Deciders:** LinearSpan Architecture Review

> **Release scope update (2026-12-18).** The [0.1.0 release criteria](../release-readiness.md)
> superseded the original requirement to migrate three applications before
> publication. Each application team owns its integration tests, performance
> checks and migration schedule. The architecture and engineering requirements
> remain in force.
>
> **SIMD backend update (2026-12-27).** Commit `479722c` (`v0.1.5`,
> [#24](https://github.com/EthanNOV56/LinearSpan/issues/24)) generalized BLIS
> `(MR, NR)` panel packing and added a runtime-dispatched `aarch64` NEON L1/L2/L3
> backend alongside `x86_64` AVX2+FMA, and Wave 3 (`3ec1e96`, MSRV `1.89`) added
> the runtime-dispatched `x86_64` AVX-512F+DQ+VL+FMA L1/L2/L3 backend.
>
> **Sibling crate extensions (2026-12-27).** Two default-OFF optional sibling crates extend the
> four-layer DAG without altering existing tier edges or default dependencies:
> [ADR-002](ADR-002-orthogonal-vml-sibling-crate.md) adds zero-dependency `linearspan-vml` as an
> orthogonal L0 sibling of `linearspan-core`, and
> [ADR-003](ADR-003-pure-rust-fft-sibling-crate.md) adds `linearspan-fft` as an L1 sibling of
> `linearspan-blas`.

## Context

Three downstream pure-Rust scientific computing ecosystems (`arborsum`, `statoxide`, and
`alfa.rs`) currently suffer from fragmented linear algebra stacks:

1. `statoxide` isolates `faer 0.23` inside `so-linalg`, incurring heavy compile-time RAM
   pressure (`~25` transitive crates), missing extreme-scale equilibration in SVD/SymEig,
   missing native `L^T` triangular solves, generalized symmetric EVD, and nonsymmetric real
   eigenvalues (forcing domain crates to duplicate naive `mat_mul`, `exact_pow2_scale`,
   equilibrated wrappers, `serde_mat`, and a handwritten Francis QR eigensolver).
2. `alfa.rs` juggles four incompatible matrix representations (flat row-major `&[f64]`,
   column-major `so-linalg`/`faer`, `ndarray::Array2` purely as a 2D container in
   `alfars-expr`, and `clarabel`/`amd` CSC), paying row/col transpose copies at solver
   boundaries and hand-rolling tiled SYRK, small-batch Householder QR, two-pass weighted
   MGS/FWL, and extreme-scale `SymEig` wrappers.
3. `arborsum` maintains a strict zero-heavy-dependency, zero-`rayon`, MSRV `1.88`,
   `CountingAllocator == 0`, Miri-verified core and cannot pull `faer` or `ndarray`, leaving
   its matrix views (`RowMajorView`/`ColMajorView`/`CsrView`) isolated and linear-tree /
   `gblinear` / vector-leaf extensions blocked.

## Decisions

1. **100% from-scratch pure-Rust engine:** Zero `faer`, `nalgebra`, `ndarray`, or C/Fortran
   BLAS/LAPACK dependencies in publishable crates.
2. **4-layer 5-publishable-crate workspace:**
   `linearspan-core` (L0) -> `linearspan-blas` (L1) -> independent siblings
   `{linearspan-dense, linearspan-sparse}` (L2) -> `linearspan` umbrella (L3) +
   non-published `linearspan-bench`.
3. **Dual-layout owned `Mat<T>` + non-layout-generic strided views (`MatRef`/`MatMut`):**
   Eliminates type-level layout monomorphization bloat while serving column-major
   (`statoxide`/R), row-major (`alfa.rs`/NumPy/`alfars-expr`), and strided views
   (`arborsum`) with $O(1)$ zero-copy views and $O(1)$ kernel entry layout dispatch.
4. **Scalar scope:** Sealed `Float` (`f64` + `f32`) for views/containers; `f64` first-class
   for MVP decompositions plus zero-dependency `Complex64` return type for real nonsymmetric
   eigenvalues; `f32` zero-copy views, exact widening, and basic BLAS-1/2 in MVP. Zero
   `num-complex` or complex matrix generics.
5. **Parallelism & determinism:** `Par::{Seq, Auto, Threads(n)}` + default-OFF optional
   `rayon` feature (with outer-Rayon nesting detection and `u128` FLOP thresholds) +
   minimal pluggable `ParallelExecutor` hook + fixed block-tree deterministic reductions.
6. **Dual-layer zero-allocation API:** Ergonomic allocating APIs paired with reusable
   64B-aligned `Workspace` and `*_into`/`*_in_place` APIs verified via `CountingAllocator == 0`.
7. **Quarantined `unsafe` + SIMD policy:** Permanent `#![forbid(unsafe_code)]` on
   `linearspan-dense`, `linearspan-sparse`, `linearspan`, and `linearspan-bench`. Strictly
   allowlisted `unsafe` in `linearspan-core` (64B aligned allocation), `linearspan-blas`,
   `linearspan-fft`, and `linearspan-vml` (runtime-dispatched `x86_64` AVX2+FMA, `x86_64`
   AVX-512F+DQ+VL+FMA, and `aarch64` NEON microkernels), with a pure-safe scalar fallback
   (`--no-default-features`), `mul_add` scalar oracle parity, and Miri strict-provenance +
   Miri AVX2 / AVX-512 / cross-arch `aarch64` verification.
8. **Pure-linalg MVP scope:** Includes Cholesky, LU, Blocked/ColPiv/Small/Givens QR, Thin
   SVD, SymEig, GenSymEig, Real Schur / Francis QR, Lyapunov/Sylvester/Woodbury/Kron/Khatri-Rao,
   relative-offset CSR/CSC, SpMV/SpMM, Jacobi-PCG, AMD ordering, Simplicial Sparse Cholesky,
   Banded SPD Cholesky, Takahashi trace, and exact scalar numerics (`ExactAccumulator`,
   `two_sum`, `dd_add_with_err`, `neumaier_sum`, `l2_norm`, `exact_pow2_scale`). Domain logic
   (HDFE, group reductions, `accurate_mean`, simplex projection, conic IPM `clarabel`) stays
   in downstream domain crates.
9. **Two-wave MVP strategy for SymEig & SVD:** Wave 1 ships blocked reduction + implicit QR /
   Golub–Kahan zero-shift QR to unblock all downstream correctness and serve as an in-repo
   differential oracle; Wave 2 lands Cuppen Divide-and-Conquer + Gu–Eisenstat orthogonal
   reconstruction (size-gated `N >= 128`) before MVP closeout.
10. **Governance & MSRV:** Edition `2024`, MSRV `1.89` (bumped from `1.88` to enable stable `x86_64` AVX-512 intrinsics), `MIT OR Apache-2.0`,
    `no_build_rs`, strict lint ratchet, structural hygiene (`0` `mod.rs`, `0` `#[path]`,
    `0` prod `pub use *`, `0` single-file subdirs, `max_prod_loc <= 1550`).

## Alternatives Considered

- **Wrapping `faer` as a facade:** Rejected because it cannot serve zero-heavy-dependency
  `arborsum`, preserves `faer`'s ~25-crate compile-time footprint, and leaves `alfa.rs`
  row-major/small-batch workloads paying adapter overhead.
- **Compile-time layout generics (`Mat<T, L>`):** Rejected because it multiplies
  monomorphization compile times and complicates every downstream solver signature without
  meaningful runtime gain over $O(1)$ entry-point unit-stride dispatch.
- **Single-crate workspace:** Rejected because crate-level `#![forbid(unsafe_code)]` cannot
  isolate high-level decompositions from SIMD microkernels in the same crate.
  Concurrent changes would also contend on shared files.
- **Deferring Divide-and-Conquer SVD/SymEig to v0.2:** Rejected because medium-large dense
  covariance matrices ($N = 500\text{--}2000$ in `alfa.rs`) require D&C to match `faer`
  throughput. The initial QR implementation provides an independent check on
  the divide-and-conquer solver.

## Consequences

- `linearspan-core` and `linearspan-blas` become immediately usable by `arborsum` with zero
  external dependencies.
- Separate crates let contributors work on kernels, solvers and independent
  checks in parallel with distinct ownership and safety boundaries.
- LinearSpan verifies library operations and their performance. Application
  maintainers decide when to integrate and test a release.
