<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/dark/logo.svg">
    <img src="assets/brand/light/logo.svg" width="460" alt="LinearSpan">
  </picture>
</h1>

<p align="center"><em>A basis you can count on.</em></p>

LinearSpan is a pure-Rust numerical linear algebra workspace designed for zero-copy
dual-layout workloads, zero-allocation hot loops, extreme-scale numerical accuracy,
deterministic execution, and zero mandatory external dependencies.

> **Status:** Workspace scaffold and L0/L1 baseline (`l2_norm`, `exact_pow2_scale`, `dot`,
> core vocabulary types, and automated policy/lint/MSRV gates) are implemented and verified.
> Full BLAS-2/3, AVX2+FMA microkernels, dense decompositions, sparse solvers, and downstream
> migrations (`arborsum`, `statoxide`, `alfa.rs`) are specified under [docs/](docs/ARCHITECTURE.md)
> and staged for Swarm execution in [docs/developer/swarm-mvp-plan.md](docs/developer/swarm-mvp-plan.md).

## Workspace Architecture

LinearSpan uses a strictly acyclic 4-layer workspace (`Edition 2024`, MSRV `1.88`, `MIT OR Apache-2.0`):

| Layer | Crate | Safety Policy | Responsibility |
| :--- | :--- | :--- | :--- |
| **L0 (`core`)** | `linearspan-core` | `#![deny(unsafe_code)]` (allowlist only) | Errors, `Layout`, `Par`, sealed `Float`, `Complex64`, strided `MatRef`/`MatMut`, dual-layout `Mat`, 64B-aligned `Workspace`, exact scalar numerics (`ExactAccumulator`, `two_sum`, `neumaier_sum`, `l2_norm`, `exact_pow2_scale`) |
| **L1 (`blas`)** | `linearspan-blas` | `#![deny(unsafe_code)]` (SIMD allowlist only) | BLAS-1/2/3 (`dot`, `gemv`, `symv`, `gemm`, `syrk`, `trsv`, `trsm`), Householder/Givens kernels, pure-safe scalar oracles, runtime-dispatched AVX2+FMA microkernels |
| **L2 (`solver`)** | `linearspan-dense` | `#![forbid(unsafe_code)]` | Cholesky, LU, Blocked/ColPiv/Small/Givens QR, Thin & Divide-and-Conquer SVD, Symmetric & Generalized Symmetric-Definite EVD, Real Schur nonsymmetric EVD, Lyapunov/Sylvester/Woodbury/Kronecker/Khatri-Rao |
| **L2 (`solver`)** | `linearspan-sparse` | `#![forbid(unsafe_code)]` | Relative-offset CSR/CSC views & owned matrices, SpMV/SpMM, Jacobi-PCG, AMD fill-reducing ordering, simplicial sparse Cholesky, banded SPD Cholesky, Takahashi banded inverse trace |
| **L3 (`facade`)** | `linearspan` | `#![forbid(unsafe_code)]` | Unified umbrella re-export (`default = ["dense", "sparse", "simd"]`; optional `rayon`, `serde`) |
| **L3 (dev)** | `linearspan-bench` | `#![forbid(unsafe_code)]`, `publish = false` | Throughput, allocation, and differential oracle harness (vs. `faer`, SciPy/LAPACK, NIST StRD) |

## Quickstart

```rust
use linearspan::l2_norm;

assert_eq!(l2_norm(&[3.0, -4.0]), 5.0);
assert!(l2_norm(&[3e200, 4e200]).is_finite());
```

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [ADR-001: Four-Layer Pure-Rust Architecture](docs/developer/decisions/ADR-001-four-layer-pure-rust-architecture.md)
- [Core Specification (`linearspan-core`)](docs/developer/specifications/core.md)
- [BLAS Specification (`linearspan-blas`)](docs/developer/specifications/blas.md)
- [Dense Solver Specification (`linearspan-dense`)](docs/developer/specifications/dense.md)
- [Sparse & Banded Specification (`linearspan-sparse`)](docs/developer/specifications/sparse.md)
- [MVP Swarm Execution Plan](docs/developer/swarm-mvp-plan.md)
- [Engineering & Agent Guidelines](AGENTS.md)
- [Brand assets and logo construction](assets/brand/README.md)

## Verification

```bash
just check      # fmt, clippy (-D warnings), policy guard, cargo-deny, rustdoc, cargo check
just msrv       # verify Rust 1.88 MSRV across all publishable crates
just test       # workspace unit, integration, and doc tests
just miri       # Miri strict-provenance checks on L0/L1 crates
just miri-avx2  # Miri strict-provenance + AVX2+FMA checks on L1 SIMD kernels
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
