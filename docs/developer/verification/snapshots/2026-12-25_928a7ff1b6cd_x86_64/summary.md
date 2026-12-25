# Post-0.1.4 Wave 4 Formal Release Verification Snapshot (`928a7ff1b6cd`)

Quiet-machine formal release verification snapshot captured on `main` at
`928a7ff1b6cd` (`2026-12-25`) on `Intel(R) Core(TM) Ultra 9 285H` (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`, `coverage`,
`wave3`, `wave4`, `bench`, and 4T rival runs; `taskset -c 2` for `sweeps`,
1T rival runs, and P-core small runs; `taskset -c 8` for E-core small runs).

## Verification, Miri, Oracle & Packaging Gates

- **Policy & API coverage (`tools/check_policy.py`):** PASS `7/7` (`347/347`
  live oracle coverage, `347/347` benchmark coverage, `0` tracked gaps, `9`
  audited `unsafe` files, `190` `.rs` files, max prod LOC `1522 <= 1550`,
  hygiene clean across `318` files).
- **CI, MSRV, all-features & pure-safe scalar fallback:** `just ci` (`fmt`,
  `clippy -D warnings`, `policy`, `cargo-deny`, `doc-check`, `cargo check`,
  `just msrv` `+1.88`, workspace unit/integration/doctests, `73/73` Python
  tool tests, `test-no-simd`, `test-serde`), `just lint-no-simd`,
  `cargo test --workspace --all-features`, and
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`
  ALL PASS.
- **Miri strict-provenance (`linearspan-core` + `linearspan-blas`, verified on
  `21831848`; zero L0/L1 changes since):**
  - `just miri` (`x86_64`, `-Zmiri-strict-provenance`): `94` core +
    `zero_alloc_arena` + `137` blas PASS.
  - `just miri-avx2` (`x86_64`, `+avx2,+fma`): `137/137` blas PASS (including
    native BLIS triangular `gemmt` AVX2 microkernels).
  - Cross-arch `aarch64-unknown-linux-gnu` Miri (`-Zmiri-strict-provenance`):
    `blas3::gemm::tests::gemm_rounds_at_the_same_depth_with_packed_and_direct_inputs`,
    `simd::` (`7/7` NEON), and `blas3::gemmt::` (`3/3`) ALL PASS.
- **Rust & Python Oracles:**
  - `--oracles`: ALL PASS — NIST StRD `6/6`, `faer 0.23.2` differential
    `13/13`, full API coverage `14/14` (incl. `LowRankWoodbury` and
    `WeightedOrthogonalProjector`), AMD `0.2.2` `4/4`.
  - `--scipy`: ALL PASS — NumPy/SciPy `91/91`, Analytic/exact `25/25`.
- **Packaging (`just publish-check`):** PASS — all 5 publishable crates
  (`linearspan-core`, `linearspan-blas`, `linearspan-dense`,
  `linearspan-sparse`, `linearspan`) packaged and verified in dependency order.

## Formal Release Timing Gates (`runs=3` Ecosystem & Main, `runs=5` Small)

- **All-rivals 0.1.0 release check (`--release-0-1 --all-rivals`, `runs=3`,
  314 pairs across 98 workloads and 4 suites): PASS (`exit_code=0`).**
  - Required (`105` pairs, 28 workloads across 6 operations): **`93` wins,
    `12` within 1.5× limit, `0` over, `0` invalid**.
  - Follow-up (`209` pairs): **`196` wins, `12` within 1.5× limit, `0` over,
    `1` baseline invalid** (`nalgebra 0.34.2 ThinSvd 1024x1024`, seed
    `345195328`). **All 3 former `>1.5×` follow-up gaps from Wave 3 are now
    cleared** (`SymEig 256 4T` vs `numpy` `1.891× -> 0.994×` **WIN**;
    `GenSymEig 128` vs `scipy-eigh-gen` `1.512× -> 1.003×` WITHIN and vs
    `eigen` `1.355× -> 0.892×` **WIN**; `GenSymEig 256` vs `scipy-eigh-gen`
    `1.674× -> 1.001×` WITHIN and vs `eigen` `1.051× -> 0.632×` **WIN**).
  - Zero LinearSpan validation failures across all 314 pairs × 3 runs.
  - All-rivals workload win report: **`78/98`** workloads faster in every run
    against every scheduled baseline (up from `75/98` in Wave 3).

| Rival stack | Version | Strict wins | Within 1.5× | Over 1.5× | Baseline invalid |
| --- | --- | ---: | ---: | ---: | ---: |
| `faer` | `0.23.2` | `64 / 71` | `7` | `0` | `0` |
| `ndarray` | `0.17.2` | `16 / 17` | `1` | `0` | `0` |
| `nalgebra` | `0.34.2` | `46 / 48` | `1` | `0` | `1` |
| `numpy` | `2.5.5` + OpenBLAS `0.3.34` | `64 / 70` | `6` | `0` | `0` |
| SciPy drivers | `1.18.1` + OpenBLAS `0.3.31.dev` | `45 / 51` | `6` | `0` | `0` |
| `ndarray-linalg` | `0.18.1` + OpenBLAS `0.3.32` | `21 / 21` | `0` | `0` | `0` |
| `eigen` | `3.4.0` + OpenMP | `33 / 35` | `2` | `0` | `0` |
| `cholmod` | `5.3.4` + Eigen `3.4.0` | `0 / 1` | `1` | `0` | `0` |
| **Total** | **8 stacks** | **`289 / 314`** | **`24`** | **`0`** | **`1`** |

- **Small suite (`--release-0-1`, `runs=5`, 20 required pairs vs `faer 0.23.2`):**
  - P-core (`CPU 2`): **`20 / 20` strict wins** (`0` others, `0` over, `0` invalid; PASS).
  - E-core (`CPU 8`): **`19 / 20` strict wins, `1` within 1.5×** (`0` over, `0` invalid; PASS).
- **Main suite (`full-1..3.tsv`, `runs=3`, 177 paired workloads):**
  - **`157 / 177` strict wins**, `11` within 1.5×, `9` over (all 9 in Regime 5
    asymmetric baselines), `0` invalid.
  - Regimes 1–4 (`125` pairs): **`120` strict wins, `5` within 1.5×, `0` over, `0` invalid**.

## Wave 3 (`92bdfbf94e8b`) -> Wave 4 (`928a7ff1b6cd`) `--diff` Highlights

| Workload | Suite / Baseline | Wave 3 (`92bdfbf`) | Wave 4 (`928a7ff`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `SymEig vals-only N=512 (4T)` | `wave3` / `faer` vals | `13.34 ms` | `8.03 ms` | **`1.66×`** | `0.90×` -> **`1.36×`** (`1.89×` full) |
| `SymEig vals-only N=1024 (4T)` | `wave3` / `faer` vals | `59.13 ms` | `36.83 ms` | **`1.61×`** | `0.75×` -> **`1.21×`** (`1.81×` full) |
| `SymEig vals-only N=2048 (4T)` | `wave3` / `faer` vals | `354.59 ms` | `170.01 ms` | **`2.09×`** | `0.66×` -> **`1.36×`** (`2.24×` full) |
| `SymEig vals-only N=1024 / 2048 (1T)` | `wave3` / `faer` vals | `56.6 / 348.7 ms` | `51.0 / 318.2 ms` | **`1.10–1.11×`** | `1.03 / 1.32×` -> **`1.19 / 1.48×`** |
| `ColPivQr apply_qt_left 2048x32x8` | `v014` / `faer` | `85.92 us` | `46.39 us` | **`1.85×`** | `0.60×` -> **`1.07×`** |
| `GenSymEig N=128` | `v014` / `faer` | `1.035 ms` | `885.2 us` | **`1.17×`** | `1.25×` -> **`1.45×`** |
| `GenSymEig N=256` | `v014` / `faer` | `5.189 ms` | `4.129 ms` | **`1.26×`** | `1.11×` -> **`1.38×`** |
| `gemmt_upper N=256` | `wave3` / `faer_tri` | `333.2 us` | `259.1 us` | **`1.29×`** | `0.71×` -> **`0.93×`** |
| `gemmt_lower_frame N=128 / 256 / 512` | `wave3` / `faer` full | `35.6 / 293.8 / 2244 us` | `35.3 / 262.0 / 2083 us` | **`1.01–1.12×`** | `1.52–1.62×` -> **`1.60–1.74×`** |
| `3D Poisson 16^3 (N=4096) [3/6 factor]` | `sweeps` / `faer` | `4.889 ms` | `4.492 ms` | **`1.09×`** | `1.15×` -> **`1.25×`** |
| `3D Poisson 16^3 (N=4096) [3b/6 numeric]` | `sweeps` / `faer` | `3.265 ms` | `2.750 ms` | **`1.19×`** | `1.07×` -> **`1.26×`** |
| `3D Poisson 24^3 (N=13824) SparseChol+solve` | `wave3` / `faer` | `41.68 ms` | `37.87 ms` | **`1.10×`** | `0.90×` -> **`1.01×`** |

Aggregate `--diff` summaries (`92bdfbf94e8b` -> `928a7ff1b6cd`, single-run
archived TSVs):
- `v014.tsv`: `52` matched, `7` faster, `44` unchanged, `1` minor variance
  (`SymEig sqrt_psd N=256` `0.94×`, still `1.46×` vs `faer`), geomean **`1.0241×`**.
- `sweeps.tsv`: `65` matched, `5` faster, `57` unchanged, `3` variances
  (3D Poisson `solve(K=16)` still `1.28×–1.88×` vs `faer`), geomean **`1.0005×`**.
- `wave3.tsv`: `57` matched, `27` faster, `26` unchanged, `4` variances,
  geomean **`1.1029×`** (best **`2.09×`** on `SymEig vals-only N=2048 4T`).
- `bench.tsv`: `177` matched, `24` faster, `142` unchanged, `11` variances,
  geomean **`1.0088×`**.
- `scipy_ecosystem.tsv` / `ecosystem.tsv` / `eigen_ecosystem.tsv`: geomean
  **`1.0157×`** / **`1.0025×`** / **`1.0291×`** (best **`1.77×`**, **`1.49×`**,
  **`1.71×`**).

## New Wave 4 Dedicated Benchmark Highlights (`wave4.tsv`)

- **Factored Cholesky Woodbury solver (`LowRankWoodbury`, `#35`, 1T):**
  - `factor+solve` vs dense `faer 0.23.2` LLT: `N=2000, r=32` `193.6 us` vs
    `45.60 ms` (**`235.6×`**); `N=5000, r=64` `1.160 ms` vs `722.98 ms`
    (**`623.3×`**).
  - vs direct `faer` Woodbury capacitance: `factor(D+UMU')` `179.1 us`
    (**`2.11×`** at `N=2000, r=32`) and `1.450 ms` (**`1.38×`** at
    `N=5000, r=64`); `factor(D+aB'B)` `939.2 us` (**`1.07×`** at `N=5000, r=64`);
    `16x solve_in_place` `144.7 us` (**`1.20×`** at `N=2000, r=32`) and
    `728.9 us` (**`1.49×`** at `N=5000, r=64`).
- **Weighted orthogonal complement projector (`WeightedOrthogonalProjector`, `#36`, 1T):**
  - `build+project` vs dense expanded `[E, X]` `faer 0.23.2` QR: `m=2000, B=100, k=10`
    `260.7 us` vs `1.878 ms` (**`7.20×`**); `m=5000, B=200, k=12` `831.0 us` vs
    `13.18 ms` (**`15.86×`**).
  - vs partitioned `faer` QR: `16x project_in_place` `162.4 us` (`0.99×` at
    `m=2000`) and `433.7 us` (**`1.24×`** at `m=5000`).
