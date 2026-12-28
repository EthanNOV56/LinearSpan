<h1 align="center">
  <a href="https://linearspan.ethannov56.dev/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/dark/signature.svg">
      <img src="assets/brand/light/signature.svg" width="500" alt="LinearSpan — A basis you can count on.">
    </picture>
  </a>
</h1>

<p align="center">
  <strong>Dense, sparse and banded linear algebra in pure Rust.</strong><br>
  Borrow your data, factor a matrix once and reuse it across solves.
</p>

<p align="center">
  <a href="https://crates.io/crates/linearspan"><img alt="crates.io version" src="https://img.shields.io/crates/v/linearspan?color=253DFA"></a>
  <a href="https://docs.rs/linearspan/"><img alt="docs.rs build" src="https://img.shields.io/docsrs/linearspan?label=docs.rs"></a>
  <a href="Cargo.toml"><img alt="Requires Rust 1.89 or later" src="https://img.shields.io/badge/Rust-1.89%2B-46506A"></a>
</p>

<p align="center">
  <a href="https://linearspan.ethannov56.dev/">Website</a> ·
  <a href="#install">Install</a> ·
  <a href="docs/user-guide/README.md">User guide</a> ·
  <a href="https://docs.rs/linearspan/">API reference</a> ·
  <a href="docs/developer/verification/benchmarks.md">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

## Install

```sh
cargo add linearspan@0.1
```

LinearSpan requires Rust 1.89 or later. The [default features](#cargo-features)
include dense and sparse solvers and SIMD kernels. You need no third-party
crates or native BLAS libraries.

To edit `Cargo.toml` directly, add LinearSpan under `[dependencies]`.

```toml
[dependencies]
linearspan = "0.1"
```

## Solve a linear system

For a symmetric positive definite (SPD) matrix, use Cholesky. This example solves
`4x + 2y = 6` and `2x + 3y = 5`. Keep the factor to solve for new right-hand sides.

```rust
use linearspan::{Cholesky, ColRef, MatRef, Result};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[4.0, 2.0, 2.0, 3.0], 2, 2)?;
    let b = ColRef::from_slice(&[6.0, 5.0]);
    let factor = Cholesky::factor(a)?;
    let x = factor.solve(b)?;
    assert!((x[0] - 1.0).abs() < 1e-14);
    assert!((x[1] - 1.0).abs() < 1e-14);
    Ok(())
}
```

## Borrow a matrix

A row-major buffer stores consecutive rows. For consecutive columns use
`MatRef::from_col_major_slice`. Selecting columns and transposing the view
leave the original buffer in place.

```rust
use linearspan::{MatRef, Result};

fn main() -> Result<()> {
    let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = MatRef::from_row_major_slice(&data, 2, 3)?;
    let last_two = a.subcols(1, 2)?;
    assert_eq!(last_two[(1, 0)], 5.0);
    assert_eq!(last_two.transpose()[(0, 1)], 5.0);
    Ok(())
}
```

## Choose an API

| Task | Start with |
| --- | --- |
| Multiply dense matrices | `blas::gemm` for an owned result, `blas::gemm_into` for reusable output and scratch, or `blas::gemmt_lower_into` / `gemmt_upper_into` for triangular output |
| Amortize matrix validation across repeated BLAS-2/3 loops | `blas::ValidatedMatRef`, `blas::ValidatedMat`, and `blas::GemmRhs` (`0`-ULP parity) |
| Run gradual-underflow BLAS-1/2 or custom FMA/SIMD closures | `blas::dot_gradual`, `blas::gemv_gradual_into`, `blas::gemv_t_gradual_into`, `blas::with_fma`, and `blas::with_simd` |
| Solve a general nonsingular square system | `Lu::factor`, then `solve` |
| Solve a diagonal-plus-low-rank SPD system (`D + α BᵀB` or `D + U M Uᵀ`) | `LowRankWoodbury::factor_low_rank_plus_diag` or `factor_general` |
| Project onto a weighted orthogonal complement | `WeightedOrthogonalProjector` or zero-alloc `WeightedOrthogonalProjectorView` (`project_mat_in_place_with_frame`) with `IndicatorSubspace` |
| Solve a full-column-rank least-squares system | `ColPivQr::factor_equilibrated`, then `solve_ls` |
| Solve least squares with dependent columns | [Basic QR or minimum-norm SVD](docs/user-guide/least-squares.md) |
| Reuse storage across sequential or outer-parallel ops | [`Workspace` multi-operator composition](docs/user-guide/composition.md) and [reusable factor buffers](crates/linearspan-dense/README.md#refit-a-changing-design) |
| Compute singular values or symmetric eigenvalues | `ThinSvd` or `SymEig` (`ThinSvd::singular_values_only*` / `SymEig::eigenvalues_only*` for values only; `GenSymEig` for `Av = λBv`) |
| Solve a sparse SPD system or compute selected inverse | [Lower CSC for `SparseCholesky` (`refactor_into`, `solve_mat_into`, `SparseSelInv::from_symbolic`) or full CSC for `solve_spd_cg_into`](docs/user-guide/storage.md#sparse-inputs) |
| Count symbolic fill for an external elimination order | [`strict_lnz_for_order`](crates/linearspan-sparse/README.md#count-fill-for-a-given-ordering) |
| Solve an SPD system stored by diagonals | `BandedCholesky` |
| Compute 1D/batched `FFT`, `RFFT`, or `DCT-II/III` (opt-in `fft` feature) | `linearspan::fft::{FftPlan, RfftPlan, DctPlan}` (`linearspan-fft`) |
| Evaluate `< 1.0 ULP` SIMD `exp`/`expm1`/`ln`/`log1p`/`sqrt`/`pow` (opt-in `vml` feature) | `linearspan::vml::{exp_*, expm1_*, ln_*, log1p_*, sqrt_*, pow_*, pow_scalar_*}` (`linearspan-vml`) |

The examples in individual crates use direct dependencies. With the
single `linearspan` dependency above, use `linearspan::core`,
`linearspan::blas`, `linearspan::dense`, `linearspan::sparse`,
`linearspan::fft` (`fft` feature), and `linearspan::vml` (`vml` feature)
where those examples use `linearspan_*`.

Dense products and solvers use `f64`. For `f32` data, `blas::dot_f32`
returns `f64` and `blas::widen_f32_to_f64` converts a slice. Dense storage
and CSR/CSC views accept either precision. Sparse products can read `f32`
matrix entries directly and use `f64` for the dense inputs and outputs.
CSR accepts a nonzero first row pointer. CSC column pointers start at zero.

## Performance & numerical verification (honest summary)

Measured on one pinned Linux `x86_64` host (**Intel Core Ultra 9 285H**,
AVX2+FMA, commit `2e254fca682f`, `2026-12-26`, `runs=3` pinned for
ecosystem/main and `runs=5` for small problems; see full tables, methodology,
and caveats in [benchmarks.md](docs/developer/verification/benchmarks.md) and
the [2026-12-26 snapshot summary](docs/developer/verification/snapshots/2026-12-26_2e254fca682f_x86_64/summary.md)):

| Rival stack | Version | Strict 3-run wins | Within 1.5× | Over 1.5× | Baseline invalid |
| --- | --- | ---: | ---: | ---: | ---: |
| `faer` | `0.23.2` | `64 / 71` | `7` | `0` | `0` |
| `ndarray` | `0.17.2` | `16 / 17` | `1` | `0` | `0` |
| `nalgebra` | `0.34.2` | `46 / 48` | `1` | `0` | `1` |
| `numpy` | `2.5.5` + OpenBLAS `0.3.34` | `66 / 70` | `4` | `0` | `0` |
| SciPy drivers | `1.18.1` + OpenBLAS `0.3.31.dev` | `50 / 51` | `1` | `0` | `0` |
| `ndarray-linalg` | `0.18.1` + OpenBLAS `0.3.32` | `21 / 21` | `0` | `0` | `0` |
| `eigen` | `3.4.0` + OpenMP | `35 / 35` | `0` | `0` | `0` |
| `cholmod` | `5.3.4` + Eigen `3.4.0` | `1 / 1` | `0` | `0` | `0` |
| **Total** | **8 stacks (98 workloads)** | **`299 / 314`** | **`14`** | **`0`** | **`1`** |

- **Additional suites on `2e254fca682f`:** `wave4` (`LowRankWoodbury` and
  `WeightedOrthogonalProjector`) **`22 / 22`** vs `faer 0.23.2`,
  `pipelines` (multi-operator composition) **`7 / 7`**, and small suite
  (`runs=5` vs `faer 0.23.2`) **`20 / 20`** on P-core (`19 / 20` on E-core,
  `1` within `1.5×`). The `1` baseline-invalid entry above is `nalgebra 0.34.2`
  `ThinSvd 1024×1024` (seed `345195328`).
- **Multi-operator composition (`pipelines.tsv`):** shared `Workspace` reuse
  beats `faer 0.23.2` by **`1.52×`** on `iter_gram_chol_solve`
  (`20×`, `10,000 × 32`), **`2.45×`** on `woodbury_projector_loop`
  (`10×`, `4,000`, `r=32`, `B=100`, `k=10`), and **`1.47×`** on
  `outer_4t_mixed_solvers` (`4T × 10`, `+1.92 MiB` 4T burst `VmHWM` delta).
- **Where rivals are faster or close (all 14 `within` pairs, `<= 1.316×`):**
  - *Extreme-scale guards and deterministic reductions:* `1e-308..1e308`
    overflow/underflow scaling adds overhead on tiny vectors
    (`L2 norm n=17`: `1.316×` vs `nalgebra`, `1.021×` vs `ndarray`), and
    fixed-order `0`-ULP reductions sit slightly behind unconstrained dot loops
    (`Dot n=4099` `1.051×` vs `faer`, `Dot n=1e6` `1.046×` vs `numpy`).
  - *Pure-Rust AVX2 `GEMM` microkernel margin on the `2e254fca` snapshot:*
    `1.007×–1.020×` (1T at `128/256/512`) and `1.004×–1.144×` (4T at
    `256/512/1024`) vs `faer`, plus `1.004×` (1T) and `1.015×` (4T) at `1024`
    vs `numpy`. In `v0.1.6` (MSRV `1.89`), portable runtime-dispatched
    `x86_64` AVX-512 (`avx512f+dq+vl+fma`) L1/L2/L3 microkernels,
    `linearspan-fft`, and `linearspan-vml` landed and were separately measured
    on a quiet Windows Zen 4 (`AMD Ryzen 7 7800X3D`, `2.6%–14.2%` CPU load)
    host (see [roadmap.md](docs/developer/roadmap.md) and
    [CHANGELOG.md](CHANGELOG.md)); a fresh 8-stack Linux snapshot is tracked
    next.
  - *4T multi-thread variance:* `LU 256 (4T)` vs `numpy` (`1.032×` worst of 3
    runs; `1.0005×` run-1 win) and `Cholesky 512 (4T)` vs `scipy-potrf`
    (`1.160×` single-run 4T jitter; `1.57×` faster on run 1).
- **Mechanical verification (`v0.1.6`, 7 publishable crates):** **`454 / 454`**
  live oracle and benchmark coverage (`0` tracked gaps), NIST StRD `6/6`,
  NumPy/SciPy `92/92`, Analytic `25/25`, Wave 4 Python `Fraction` exact-RNE,
  `scipy.fft <= 2.06e-15`, exhaustive `4.29B`-bit `f32` + 110-digit Decimal
  VML (`0.5000–0.7302 ULP`, `sqrt == 0.0000`), `0 / 8,698` non-bench
  `linearspan*` `.text` symbols `> 64 KiB` (`tools/policy/check_text_sizes.py`,
  max `49.44 KiB`), Miri strict-provenance (`x86_64`, AVX2+FMA, AVX-512, and
  cross-arch `aarch64`), `#![forbid(unsafe_code)]` in L2/L3 crates, zero
  `build.rs`, and zero mandatory external dependencies.

Reproduce the oracle suite and timing summaries locally:

```sh
cargo run --release -p linearspan-bench -- --oracles
cargo run --release -p linearspan-bench -- --bench && cargo run --release -p linearspan-bench -- --bench-pipelines
```

## Cargo features

The defaults are `dense`, `sparse` and `simd`. With `default-features = false`,
core types and scalar BLAS remain available. Add `features = ["dense", "sparse"]`
to keep both solver families with scalar BLAS. Ensure other dependencies do
not enable `simd`.

| Feature | What it enables |
| --- | --- |
| `dense` | Dense factorizations, eigensolvers, structured projectors, Woodbury and matrix equations |
| `sparse` | CSR and CSC matrices, iterative and direct solvers, selected inverse (`SparseSelInv`), banded Cholesky |
| `fft` | Optional (default OFF) pure-Rust PocketFFT-style 1D/batched `FFT`, `RFFT`, and `DCT-II/III` (`linearspan::fft`) |
| `vml` | Optional (default OFF) zero-dependency `< 1.0 ULP` SIMD `exp`/`expm1`/`ln`/`log1p`/`sqrt`/`pow` (`linearspan::vml`) |
| `simd` | Runtime dispatch for `x86_64` AVX-512 & AVX2+FMA and `aarch64` NEON kernels with pure-safe scalar fallback |
| `rayon` | Optional Rayon execution for supported operations such as parallel GEMM, batched FFT, and factorizations |
| `serde` | Optional serialization of finite `Mat<f64>` values as `(rows, columns, row_major_data)` |

For repeated products and dense factorizations, pass the token from
[`Par::with_batch`](crates/linearspan-blas/README.md#repeat-products-in-one-batch)
to the workspace-taking calls. This lets a parallel loop enter Rayon once.
Use `Par::Seq` when a caller already parallelizes over independent subproblems.

## Documentation

The [documentation index](docs/README.md) gives separate paths for using,
evaluating and contributing to LinearSpan.

- **Using the library** — [choose a solver](docs/user-guide/README.md#choose-a-solver), [borrow buffers and reuse storage](docs/user-guide/storage.md), [compose multi-operator pipelines](docs/user-guide/composition.md) or [interpret an error](docs/user-guide/README.md#when-a-solve-fails).
- **Checking results** — read the [numerical derivations](docs/developer/architecture/numerics.md), [benchmark results](docs/developer/verification/benchmarks.md) and the [2026-12-26 snapshot summary](docs/developer/verification/snapshots/2026-12-26_2e254fca682f_x86_64/summary.md).
- **Contributing** — start with the [developer guide](docs/developer/README.md) for architecture, crate contracts and verification. The [roadmap](docs/developer/roadmap.md) covers work after 0.1.0.

[Report a problem](docs/user-guide/README.md#report-a-problem) with a reproducible calculation.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
