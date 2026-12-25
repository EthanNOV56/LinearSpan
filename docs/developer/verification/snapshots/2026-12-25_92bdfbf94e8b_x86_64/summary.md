# Post-0.1.4 Wave 3 Formal Release Verification Snapshot (`92bdfbf94e8b`)

Quiet-machine formal release verification snapshot captured on `main` at
`92bdfbf94e8b` (`2026-12-25`) on `Intel(R) Core(TM) Ultra 9 285H` (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`, `coverage`,
`sweeps`, `wave3`, `bench`, and 4T rival runs; `taskset -c 2` for 1T rival
runs and P-core small runs; `taskset -c 8` for E-core small runs).

## Verification, Miri, Oracle & Packaging Gates

- **Policy & API coverage (`tools/check_policy.py`):** PASS `7/7` (`333/333`
  live oracle coverage, `333/333` benchmark coverage, `0` tracked gaps, `9`
  audited `unsafe` files, `181` `.rs` files, max prod LOC `1522 <= 1550`,
  hygiene clean across `298` files).
- **CI, MSRV, all-features & pure-safe scalar fallback:** `just ci` (`fmt`,
  `clippy -D warnings`, `policy`, `cargo-deny`, `doc-check`, `cargo check`,
  `just msrv` `+1.88`, workspace unit/integration/doctests, `73/73` Python
  tool tests, `test-no-simd`, `test-serde`), `just lint-no-simd`,
  `cargo test --workspace --all-features`, and
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`
  ALL PASS.
- **Miri strict-provenance (`linearspan-core` + `linearspan-blas`):**
  - `just miri` (`x86_64`, `-Zmiri-strict-provenance`): `94` core +
    `zero_alloc_arena` + `136` blas PASS.
  - `just miri-avx2` (`x86_64`, `+avx2,+fma`): `136/136` blas PASS (including
    `x86_avx2_eft`, `x86_avx2_small`, and AVX2 BLAS-1/tile-transpose kernels).
  - Cross-arch `aarch64-unknown-linux-gnu` Miri on `linearspan-blas` `simd::`:
    `7/7` NEON tests PASS.
- **Rust & C/Python Oracles:**
  - `--oracles`: ALL PASS — NIST StRD `6/6`, `faer 0.23.2` differential
    `13/13`, full API coverage `13/13`, AMD `0.2.2` `4/4`.
  - `--scipy`: ALL PASS — NumPy/SciPy `80/80` (including values-only `SymEig`
    and `ThinSvd` SBR checks), Analytic/exact `25/25`.
- **Packaging (`just publish-check`):** PASS — all 5 publishable crates
  (`linearspan-core`, `linearspan-blas`, `linearspan-dense`,
  `linearspan-sparse`, `linearspan`) packaged and verified in dependency order.

## Formal Release Timing Gates (`runs=3` Ecosystem & Main, `runs=5` Small)

- **All-rivals 0.1.0 release check (`--release-0-1 --all-rivals`, `runs=3`,
  314 pairs across 4 suites): PASS (`exit_code=0`).**
  - Required (`105` pairs, 28 workloads across 6 operations): **`89` wins,
    `16` within 1.5× limit, `0` over, `0` invalid**.
  - Follow-up (`209` pairs): **`194` wins, `11` within 1.5× limit, `3` over**
    (`SymEig 256 4T` vs `numpy` `1.891×`, `GenSymEig 128` vs `scipy-eigh-gen`
    `1.512×`, `GenSymEig 256` vs `scipy-eigh-gen` `1.674×`), **`1` baseline
    invalid** (`nalgebra 0.34.2 ThinSvd 1024x1024`, seed `345195328`).
  - Zero LinearSpan validation failures across all 314 pairs × 3 runs.
  - All-rivals workload win report: **`75/98`** workloads faster in every run
    against every scheduled baseline.

| Rival stack | Version | Strict wins | Tied / slower | Baseline invalid |
| --- | --- | ---: | ---: | ---: |
| `faer` | `0.23.2` | `62 / 71` | `9` | `0` |
| `ndarray` | `0.17.2` | `16 / 17` | `1` | `0` |
| `nalgebra` | `0.34.2` | `46 / 48` | `1` | `1` |
| `numpy` | `2.5.5` + OpenBLAS `0.3.34` | `61 / 70` | `9` | `0` |
| SciPy drivers | `1.18.1` + OpenBLAS `0.3.31.dev` | `46 / 51` | `5` | `0` |
| `ndarray-linalg` | `0.18.1` + OpenBLAS `0.3.32` | `21 / 21` | `0` | `0` |
| `eigen` | `3.4.0` + OpenMP | `31 / 35` | `4` | `0` |
| `cholmod` | `5.3.4` + Eigen `3.4.0` | `0 / 1` | `1` | `0` |
| **Total** | **8 stacks** | **`283 / 314`** | **`30`** | **`1`** |

- **Small suite (`--release-0-1`, `runs=5`, 20 required pairs vs `faer 0.23.2`):**
  - P-core (`CPU 2`): **`20 / 20` strict wins** (`0` others, `0` over, `0` invalid; PASS).
  - E-core (`CPU 8`): **`19 / 20` strict wins, `1` within 1.5×**
    (`Cholesky in-place 128x128` `1.215×`; `0` over, `0` invalid; PASS).
- **Main suite (`full-1..3.tsv`, `runs=3`, 177 paired workloads):**
  - **`157 / 177` strict wins** (`faer` `150/170`, `amd+strict` `1/1`,
    `jacobi-pcg-proxy` `2/2`, `penta-ldl-proxy` `4/4`, `0` failed validation).
  - Regimes 1–4 (`125` pairs): **`121 / 125` strict wins**.

## Wave 2 (`75e5e4bcbe85`) -> Wave 3 (`92bdfbf94e8b`) `--diff` Highlights

| Workload | Suite / Baseline | Wave 2 (`75e5e4b`) | Wave 3 (`92bdfbf`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Cholesky solve_refined_into N=128` | `v014` / `faer` unref | `293.47 us` | `29.26 us` | **`10.03×`** | `0.010×` -> **`0.109×`** |
| `Cholesky solve_refined_into N=512` | `v014` / `faer` unref | `4.322 ms` | `342.66 us` | **`12.61×`** | `0.007×` -> **`0.090×`** |
| `3D Poisson 16^3 (N=4096) [3/6 factor]` | `sweeps` / `faer` | `6.899 ms` | `4.889 ms` | **`1.41×`** | `0.81×` -> **`1.15×`** |
| `3D Poisson 16^3 (N=4096) [3b/6 numeric]` | `sweeps` / `faer` | `4.740 ms` | `3.265 ms` | **`1.45×`** | `0.72×` -> **`1.07×`** |
| `3D Poisson 16^3 (N=4096) [5/6 solve(16)]` | `sweeps` / `faer` | `854.09 us` | `741.74 us` | **`1.15×`** | `1.30×` -> **`1.50×`** |
| `3D Poisson 10^3 (N=1000) [5/6 solve(16)]` | `sweeps` / `faer` | `103.71 us` | `95.03 us` | **`1.09×`** | `1.91×` -> **`2.08×`** |
| `LU N=512 (4T)` | `bench` / `faer` | `748.97 us` | `580.47 us` | **`1.29×`** | `2.03×` -> **`2.77×`** |
| `LU N=1024 (4T)` | `bench` / `faer` | `4.379 ms` | `4.045 ms` | **`1.08×`** | `1.64×` -> **`1.94×`** |
| `SymEig 128x128 (4T)` | `scipy` / `scipy-evr` | `921.85 us` | `779.79 us` | **`1.18×`** | `1.46×` -> **`1.72×`** |
| `Least squares 50kx20 (4T)` | `scipy` / `scipy-gelsd` | `2.905 ms` | `2.542 ms` | **`1.14×`** | `1.55×` -> **`1.77×`** |

Aggregate `--diff` summaries (`75e5e4bcbe85` -> `92bdfbf94e8b`, single-run
archived TSVs):
- `v014.tsv`: `52` matched, `4` faster, `24` unchanged, `24` minor variances
  (`<= +11.3%`, geomean speedup **`1.0579×`**; best **`12.61×`**).
- `sweeps.tsv`: `65` matched, `4` faster, `50` unchanged, `11` variances
  (notably `Cholesky in-place N=63/64/65` shifted `+31–40%` under the blocked
  Cholesky path while remaining `2.27–2.59×` faster than `faer`; geomean
  `0.9885×`; best **`1.45×`** on 3D Poisson `16^3` numeric refactor).
- `scipy_ecosystem.tsv`: `51` matched, `3` faster, `43` unchanged, `5`
  variances (including bimodal 4T scheduler jitter in `scipy-1.tsv` on
  `Cholesky 512x512` `712 us` median / `390 us` min; `scipy-2.tsv` measures
  `396 us` median = `1.56×` vs `scipy-potrf`, and the 3-run formal release
  ratio stays `1.323×` within the `1.5×` limit).

## Wave 3 Dedicated Benchmark Highlights (`wave3.tsv`)

- **Dense look-ahead Cholesky & cooperative panel DAG LU (`#25`, `taskset -c 0-3`):**
  - `Cholesky 4T` `N=512 / 1024 / 2048`: `412 us / 2.81 ms / 16.67 ms`
    (**`1.67× / 1.28× / 2.04×`** vs `faer 0.23.2`).
  - `Cholesky 8T` `N=512 / 1024 / 2048`: `413 us / 2.18 ms / 16.76 ms`
    (**`1.59× / 1.61× / 2.07×`** vs `faer 0.23.2`).
  - `LU 4T` `N=512 / 1024 / 2048`: `612 us / 3.98 ms / 33.46 ms`
    (**`4.68× / 3.30× / 1.89×`** vs `faer 0.23.2`).
  - `LU 8T` `N=512 / 1024 / 2048`: `593 us / 4.10 ms / 32.88 ms`
    (**`2.66× / 3.22× / 2.27×`** vs `faer 0.23.2`).
- **Relaxed supernodal BLAS-3 sparse Cholesky (`#26`, 1T):**
  - `3D Poisson 10^3 (N=1000)`: `791.5 us` (**`1.44×`** vs `faer` `1.137 ms`).
  - `3D Poisson 16^3 (N=4096)`: `5.063 ms` (**`1.16×`** vs `faer` `5.865 ms`).
  - `3D Poisson 24^3 (N=13824)`: `41.68 ms` vs `faer` `37.47 ms` (`0.90×`,
    down from `105.4 ms` pre-supernodal = **`2.53×`** speedup).
- **2-Stage SBR & values-only `SymEig` / `ThinSvd` (`#27`):**
  - `ThinSvd vals-only` 1T `N=256 / 512 / 1024 / 2048`: `3.22 / 18.29 / 86.59 / 654.4 ms`
    (**`1.59× / 1.39× / 2.03× / 3.11×`** vs `faer` vals-only;
    **`2.56× / 2.49× / 3.68× / 4.80×`** vs `faer` full).
  - `ThinSvd vals-only` 4T `N=256 / 512 / 1024 / 2048`: `3.41 / 18.42 / 85.54 / 543.7 ms`
    (**`1.65× / 1.20× / 1.13× / 1.17×`** vs `faer` vals-only;
    **`2.26× / 1.74× / 1.72× / 1.76×`** vs `faer` full).
  - `SymEig vals-only` 1T `N=512 / 1024 / 2048`: `13.08 / 56.60 / 348.7 ms`
    (`0.82× / 1.03× / 1.32×` vs `faer` vals-only;
    **`1.71× / 2.32× / 2.98×`** vs `faer` full).
  - `SymEig vals-only` 4T `N=512 / 1024 / 2048`: `13.34 / 59.13 / 354.6 ms`
    (**`1.19× / 1.20× / 1.12×`** vs `faer` full).
- **Triangular-output `gemmt` & AVX2 symmetric-lower EFT:**
  - `gemmt_lower_frame` `N=128 / 256 / 512`: `35.61 us / 293.8 us / 2.244 ms`
    (**`1.54× / 1.52× / 1.62×`** faster than `faer` full GEMM).
  - `compensated_symv_lower` `N=128 / 512`: `5.90 us / 81.17 us` (powering the
    **`10.03×–12.61×`** speedup in `Cholesky::solve_refined_into`).
- **SIMD portability & MSRV scope (`#24`):** Generalized BLIS `(MR, NR)`
  packing, complete `aarch64` NEON L1/L2/L3 backend (verified under cross-arch
  Miri), and AVX2 BLAS-1 + `4×4` tile-transpose SIMD landed under MSRV `1.88`.
  `x86_64` AVX-512 microkernels remain deferred until a future workspace MSRV
  `1.89+` bump (AVX-512 intrinsics stabilized in Rust 1.89).
