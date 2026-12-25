# Post-0.1.4 Wave 5 Formal Release Verification Snapshot (`1cc6e244c556`)

Quiet-machine formal release verification snapshot captured on `main` at
`1cc6e244c556` (`2026-12-26`) on `Intel(R) Core(TM) Ultra 9 285H` (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`, `coverage`,
`wave3`, `wave4`, `bench`, and 4T rival runs; `taskset -c 2` for `sweeps`,
1T rival runs, and P-core small runs; `taskset -c 8` for E-core small runs).

## Verification, Miri, Oracle & Packaging Gates

- **Policy & API coverage (`tools/check_policy.py`):** PASS `7/7` (`347/347`
  live oracle coverage, `347/347` benchmark coverage, `0` tracked gaps, `9`
  audited `unsafe` files, `196` `.rs` files, max prod LOC `1546 <= 1550`,
  hygiene clean across `336` files).
- **CI, MSRV, all-features & pure-safe scalar fallback:** `just ci` (`fmt`,
  `clippy -D warnings`, `policy`, `cargo-deny`, `doc-check`, `cargo check`,
  `just msrv` `+1.88`, workspace unit/integration/doctests, `73/73` Python
  tool tests, `test-no-simd`, `test-serde`), `just lint-no-simd`,
  `cargo test --workspace --all-features`, and
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`
  ALL PASS.
- **Miri strict-provenance (`linearspan-core` + `linearspan-blas`, verified on
  `edf9e322` / `797b0eae`; zero L0/L1 edits since):**
  - `just miri` (`x86_64`, `-Zmiri-strict-provenance`): PASS.
  - `just miri-avx2` (`x86_64`, `+avx2,+fma`): `137/137` blas + `zero_alloc_blas`
    PASS (including register-resident `gemmt` epilogues and small GEMM/trsm/trmm).
  - Cross-arch `aarch64-unknown-linux-gnu` Miri (`-Zmiri-strict-provenance`):
    `gemm_rounds_at_the_same_depth_with_packed_and_direct_inputs` (`1/1`),
    `simd::` (`7/7` NEON), and `blas3::gemmt::` (`3/3`) ALL PASS.
- **Rust & Python Oracles:**
  - `--oracles`: ALL PASS — NIST StRD `6/6`, `faer 0.23.2` differential
    `13/13`, full API coverage `14/14`, AMD `0.2.2` `4/4`.
  - `--scipy`: ALL PASS — NumPy/SciPy `91/91`, Analytic/exact `25/25`.
- **Packaging (`just publish-check`):** PASS — all 5 publishable crates
  (`linearspan-core`, `linearspan-blas`, `linearspan-dense`,
  `linearspan-sparse`, `linearspan`) packaged and verified in dependency order.

## Formal Release Timing Gates (`runs=3` Ecosystem & Main, `runs=5` Small)

- **All-rivals 0.1.0 release check (`--release-0-1 --all-rivals`, `runs=3`,
  314 pairs across 98 workloads and 4 suites): PASS (`exit_code=0`) — ZERO
  OVERRUNS ACROSS ALL 314 PAIRS, 51/51 SCIPY CLEAN SWEEP, 21/21 NDARRAY-LINALG
  CLEAN SWEEP, 34/35 EIGEN!**
  - Required (`105` pairs, 28 workloads across 6 operations): **`91` wins,
    `14` within 1.5× limit, `0` over, `0` invalid**.
  - Follow-up (`209` pairs): **`206` wins, `2` within 1.5× limit**
    (`Grid 50x50 direct SPD` vs `eigen` `1.199×` and `cholmod` `1.104×`),
    **`0` over, `1` baseline invalid** (`nalgebra 0.34.2 ThinSvd 1024x1024`,
    seed `345195328`).
  - Zero LinearSpan validation failures across all 314 pairs × 3 runs.
  - All-rivals workload win report: **`85/98`** workloads faster in every run
    against every scheduled baseline (up from `78/98` in Wave 4 and `75/98`
    in Wave 3).

| Rival stack | Version | Strict wins | Within 1.5× | Over 1.5× | Baseline invalid |
| --- | --- | ---: | ---: | ---: | ---: |
| `faer` | `0.23.2` | `65 / 71` | `6` | `0` | `0` |
| `ndarray` | `0.17.2` | `16 / 17` | `1` | `0` | `0` |
| `nalgebra` | `0.34.2` | `46 / 48` | `1` | `0` | `1` |
| `numpy` | `2.5.5` + OpenBLAS `0.3.34` | `64 / 70` | `6` | `0` | `0` |
| SciPy drivers | `1.18.1` + OpenBLAS `0.3.31.dev` | **`51 / 51`** | `0` | `0` | `0` |
| `ndarray-linalg` | `0.18.1` + OpenBLAS `0.3.32` | **`21 / 21`** | `0` | `0` | `0` |
| `eigen` | `3.4.0` + OpenMP | **`34 / 35`** | `1` | `0` | `0` |
| `cholmod` | `5.3.4` + Eigen `3.4.0` | `0 / 1` | `1` | `0` | `0` |
| **Total** | **8 stacks** | **`297 / 314`** | **`16`** | **`0`** | **`1`** |

- **Remaining 16 `WITHIN` pairs (all `<= 1.302×`, `0` over `1.5×`):**
  - Follow-up (only 2/209): `Grid 50x50 direct SPD` vs `eigen` (`1.199×`) and
    `cholmod` (`1.104×`).
  - Required (14/105): `Dot n=4099` vs `faer` (`1.019×`), `Dot n=1e6` vs `numpy`
    (`1.020×`), `L2 norm n=17` vs `ndarray` (`1.048×`) & `nalgebra` (`1.302×`),
    `GEMM 128/256/512` 1T vs `faer` (`1.019×–1.031×`), `GEMM 256/512` 4T vs
    `faer` (`1.017×–1.025×`), `GEMM 256/512/1024` 4T vs `numpy` (`1.021×–1.077×`),
    `LU 1024` 1T vs `numpy` (`1.016×`), `LU 256` 4T vs `numpy` (`1.142×`).
- **Small suite (`--release-0-1`, `runs=5`, 20 required pairs vs `faer 0.23.2`):**
  - P-core (`CPU 2`): **`20 / 20` strict wins** (`0` others, `0` over, `0` invalid; PASS).
  - E-core (`CPU 8`): **`19 / 20` strict wins, `1` within 1.5×** (`0` over, `0` invalid; PASS).
- **Main suite (`full-1..3.tsv`, `runs=3`, 177 paired workloads):**
  - **`161 / 177` strict wins**, `7` within 1.5×, `9` over (all 9 in Regime 5
    asymmetric baselines), `0` invalid.
  - Regimes 1–4 (`125` pairs): **`123` strict wins, `2` within 1.5×, `0` over, `0` invalid**.

## Wave 4 (`928a7ff1b6cd`) -> Wave 5 (`1cc6e244c556`) `--diff` Highlights

| Workload | Suite / Baseline | Wave 4 (`928a7ff`) | Wave 5 (`1cc6e24`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `RealSchur 256` | `scipy-schur` | `20.43 ms` | `14.68 ms` | **`1.39×`** | `0.83×` -> **`1.16×`** (`1.86×` vs `faer`) |
| `RealSchur 64` | `eigen` | `537.8 us` | `380.2 us` | **`1.41×`** | `0.94×` -> **`1.35×`** (`1.70×` vs SciPy) |
| `SymEig 512 (4T)` | `scipy-evd` | `11.29 ms` | `6.32 ms` | **`1.79×`** | `0.87×` -> **`1.56×`** (`1.64×` vs NumPy) |
| `SymEig 128 (4T)` | `numpy` | `696.0 us` | `567.2 us` | **`1.23×`** | `0.90×` -> **`1.10×`** (`1.18×` vs SciPy) |
| `SymEig 256 (4T)` | `numpy` | `2.077 ms` | `1.511 ms` | **`1.38×`** | `1.18×` -> **`1.62×`** (`2.75×` vs `faer`) |
| `SymEig 1024 (4T)` | `numpy` | `46.53 ms` | `41.13 ms` | **`1.13×`** | `1.26×` -> **`1.44×`** (`1.71×` vs `faer`) |
| `GenSymEig 128 / 256` | `scipy-eigh-gen` | `891 / 4103 us` | `767 / 3526 us` | **`1.16×`** | `1.00–1.02×` -> **`1.17–1.19×`** (`1.61–1.68×` vs `faer`) |
| `SymEig vals-only 512 (1T / 4T)` | `wave3` / `faer` vals | `11.24 / 8.03 ms` | `6.13 / 4.03 ms` | **`1.83× / 1.99×`** | `0.98 / 1.36×` -> **`1.79× / 2.71×`** |
| `WOrthProj project_mat_into 2k / 5k` | `wave4` / `faer` | `168.5 / 455.7 us` | `55.9 / 159.5 us` | **`3.02× / 2.86×`** | `0.63×` -> **`1.77× / 1.77×`** |
| `WOrthProj build 2k / 5k` | `wave4` / `faer` | `250.3 / 770.8 us` | `122.2 / 379.6 us` | **`2.05× / 2.03×`** | `0.78–0.85×` -> **`1.52–1.63×`** (`29.8×` vs `[E,X]`) |
| `Woodbury solve_mat_into 2k / 5k` | `wave4` / `faer` | `136.9 / 688.6 us` | `70.1 / 342.2 us` | **`1.95× / 2.01×`** | `0.54–0.66×` -> **`1.04× / 1.33×`** |
| `Woodbury factor(D+aB'B) 2k / 5k (1T)` | `wave4` / `faer` | `150.8 / 939.2 us` | `97.0 / 623.8 us` | **`1.55× / 1.51×`** | `0.74 / 1.07×` -> **`1.14× / 1.61×`** (`854×` vs LLT) |
| `GEMM N=12 (1T, reuse)` | `sweeps` / `faer` | `94.6 ns` | `62.0 ns` | **`1.53×`** | `0.80×` -> **`1.22×`** |
| `trmm_lower_left N=128 / 512` | `v014` / `faer` | `40.3 / 2347 us` | `36.2 / 2090 us` | **`1.11× / 1.12×`** | `0.90–0.99×` -> **`0.96–1.03×`** |
| `gemmt_lower_frame N=256 / 512` | `wave3` / full `faer` | `262 / 2083 us` | `250 / 1972 us` | **`1.05× / 1.06×`** | `1.71–1.74×` -> **`1.79–1.88×`** (`0.97–0.99×` vs `faer_tri`) |

Aggregate `--diff` summaries (`928a7ff1b6cd` -> `1cc6e244c556`, positive geomean
across all 8 suites):
- `v014.tsv`: `52` matched, `19` faster, `31` unchanged, `2` variances, geomean **`1.0551×`**.
- `sweeps.tsv`: `65` matched, `7` faster, `54` unchanged, `4` variances, geomean **`1.0157×`**.
- `wave3.tsv`: `57` matched, `19` faster, `34` unchanged, `4` variances, geomean **`1.0646×`**.
- `wave4.tsv`: `22` matched, `17` faster, `2` unchanged, `3` variances (`10/10` 1T Woodbury and `8/8` WOrthProj beat `faer`; single-run 4T Woodbury `5000x64` had 4T scheduler jitter), geomean **`1.4566×`**.
- `bench.tsv`: `177` matched, `38` faster, `131` unchanged, `8` variances, geomean **`1.0363×`**.
- `scipy_ecosystem.tsv` / `ecosystem.tsv` / `eigen_ecosystem.tsv`: geomean **`1.0587×`** / **`1.0315×`** / **`1.0610×`**.
