# Post-0.1.4 Wave 6 Formal Release Verification Snapshot (`2e254fca682f`)

Quiet-machine formal release verification snapshot captured on `main` at
`2e254fca682f` (`2026-12-26`) on `Intel(R) Core(TM) Ultra 9 285H` (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`, `coverage`,
`wave3`, `wave4`, `pipelines`, `bench`, and 4T rival runs; `taskset -c 2` for
`sweeps`, 1T rival runs, and P-core small runs; `taskset -c 8` for E-core small
runs).

## Verification, Miri, Oracle & Packaging Gates

- **Policy & API coverage (`tools/check_policy.py`):** PASS `7/7` (`347/347`
  live oracle coverage, `347/347` benchmark coverage, `0` tracked gaps, `9`
  audited `unsafe` files, `201` `.rs` files, max prod LOC `1546 <= 1550`,
  hygiene clean across `353` files).
- **CI, MSRV, all-features & pure-safe scalar fallback:** `just ci` (`fmt`,
  `clippy -D warnings`, `policy`, `cargo-deny`, `doc-check`, `cargo check`,
  `just msrv` `+1.88`, workspace unit/integration/doctests, `73/73` Python
  tool tests, `test-no-simd`, `test-serde`), `just lint-no-simd`,
  `cargo test --workspace --all-features`, and
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`
  ALL PASS.
- **Miri strict-provenance (`linearspan-core` + `linearspan-blas`, re-run on
  `2e254fca682f` after L0 TLS workspace pool addition):**
  - `just miri` (`x86_64`, `-Zmiri-strict-provenance`): PASS (`linearspan-core`,
    `zero_alloc_arena`, and `linearspan-blas` `137/137`).
  - `MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-core --test tls_workspace_pool`:
    PASS (shared bounded `<= 16 MiB` TLS `Workspace` pool + re-entrancy & drop
    checks).
  - `just miri-avx2` (`x86_64`, `+avx2,+fma`): `137/137` blas +
    `zero_alloc_blas` PASS.
  - Cross-arch `aarch64-unknown-linux-gnu` Miri (`-Zmiri-strict-provenance`,
    verified on `edf9e322`; zero `linearspan-blas` edits since):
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
  314 pairs across 98 workloads and 4 suites): PASS (`exit_code=0`) — `299/314`
  STRICT WINS, ZERO OVERRUNS, 35/35 EIGEN CLEAN SWEEP, 1/1 CHOLMOD CLEAN SWEEP,
  21/21 NDARRAY-LINALG CLEAN SWEEP!**
  - Required (`105` pairs, 28 workloads across 6 operations): **`92` wins
    (+1 vs Wave 5), `13` within 1.5× limit, `0` over, `0` invalid**.
  - Follow-up (`209` pairs): **`207` wins (+1 vs Wave 5), `1` within 1.5×
    limit** (`Cholesky 512x512 4T` vs `scipy-potrf` `1.160×`), **`0` over,
    `1` baseline invalid** (`nalgebra 0.34.2 ThinSvd 1024x1024`, seed
    `345195328`).
  - Zero LinearSpan validation failures across all 314 pairs × 3 runs.
  - All-rivals workload win report: **`85/98`** workloads faster in every run
    against every scheduled baseline (newly flipped to all-rivals PASS:
    `Grid 50x50 direct SPD (owned)` and `LU factor+solve 1024x1024 (1T)`).

| Rival stack | Version | Strict wins | Within 1.5× | Over 1.5× | Baseline invalid |
| --- | --- | ---: | ---: | ---: | ---: |
| `faer` | `0.23.2` | `64 / 71` | `7` | `0` | `0` |
| `ndarray` | `0.17.2` | `16 / 17` | `1` | `0` | `0` |
| `nalgebra` | `0.34.2` | `46 / 48` | `1` | `0` | `1` |
| `numpy` | `2.5.5` + OpenBLAS `0.3.34` | **`66 / 70`** | `4` | `0` | `0` |
| SciPy drivers | `1.18.1` + OpenBLAS `0.3.31.dev` | `50 / 51` | `1` | `0` | `0` |
| `ndarray-linalg` | `0.18.1` + OpenBLAS `0.3.32` | **`21 / 21`** | `0` | `0` | `0` |
| `eigen` | `3.4.0` + OpenMP | **`35 / 35`** | `0` | `0` | `0` |
| `cholmod` | `5.3.4` + Eigen `3.4.0` | **`1 / 1`** | `0` | `0` | `0` |
| **Total** | **8 stacks** | **`299 / 314`** | **`14`** | **`0`** | **`1`** |

- **Remaining 14 `WITHIN` pairs (all `<= 1.316×`, `0` over `1.5×`):**
  - Follow-up (only `1/209`): `Cholesky 512x512 4T` vs `scipy-potrf` (`1.160×`,
    single-run 4T jitter; run 1 was `1.57×` faster than `scipy-potrf`).
  - Required (`13/105`): `Dot n=4099` vs `faer` (`1.051×`), `Dot n=1e6` vs
    `numpy` (`1.046×`), `L2 norm n=17` vs `ndarray` (`1.021×`) & `nalgebra`
    (`1.316×`), `GEMM 128/256/512` 1T vs `faer` (`1.007×–1.020×`), `GEMM 1024`
    1T vs `numpy` (`1.004×`), `GEMM 256/512/1024` 4T vs `faer`
    (`1.004×–1.144×`), `GEMM 1024` 4T vs `numpy` (`1.015×`), `LU 256` 4T vs
    `numpy` (`1.032×`, narrowed from `1.142×` in Wave 5 with a `1.0005×` run-1
    win).
- **Small suite (`--release-0-1`, `runs=5`, 20 required pairs vs `faer 0.23.2`):**
  - P-core (`CPU 2`): **`20 / 20` strict wins** (`0` others, `0` over, `0` invalid; PASS).
  - E-core (`CPU 8`): **`19 / 20` strict wins, `1` within 1.5×** (`0` over, `0` invalid; PASS).
- **Main suite (`full-1..3.tsv`, `runs=3`, 177 paired workloads):**
  - **`161 / 177` strict wins**, `8` within 1.5×, `8` over (all 8 in Regime 5
    asymmetric baselines), `0` invalid.
  - Regimes 1–4 (`125` pairs): **`123` strict wins, `2` within 1.5×, `0` over, `0` invalid**.

## Wave 5 (`1cc6e244c556`) -> Wave 6 (`2e254fca682f`) `--diff` Highlights

| Workload | Suite / Baseline | Wave 5 (`1cc6e24`) | Wave 6 (`2e254fc`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Grid 50x50 direct SPD (owned)` | `eigen` | `1,078.5 us` | `649.0 us` | **`1.66×`** | `0.83×` -> **`1.41×`** (3-run WIN; `35/35`) |
| `Grid 50x50 direct SPD (owned)` | `cholmod` | `1,070.4 us` | `647.2 us` | **`1.65×`** | `0.91×` -> **`1.50×`** (3-run WIN; `1/1`) |
| `Grid 50x50 direct SPD (owned)` | `scipy-SuperLU` | `1,081.2 us` | `654.3 us` | **`1.65×`** | `2.16×` -> **`3.57×`** (`1.44×` vs `faer`) |
| `3D Poisson n=10 (N=1000) numeric-only` | `sweeps` / `faer` | `352.2 us` | `202.4 us` | **`1.74×`** | `1.68×` -> **`2.99×`** |
| `3D Poisson n=10 (N=1000) factor` | `sweeps` / `faer` | `774.3 us` | `549.3 us` | **`1.41×`** | `1.42×` -> **`2.01×`** (`1.34×` full solve) |
| `3D Poisson n=16 (N=4096) ordering / factor` | `sweeps` / `amd` & `faer` | `1.010 / 4.521 ms` | `0.932 / 4.406 ms` | **`1.08× / 1.03×`** | **`1.68×`** vs `amd` / **`1.29×`** vs `faer` |
| `Woodbury factor(D+aB'B) N=5000 r=64 (4T)` | `wave4` / `faer` | `1,657.7 us` | `353.3 us` | **`4.69×`** | `0.45×` -> **`2.13×`** |
| `Woodbury factor(D+UMU') N=2000 r=32 (4T)` | `wave4` / `faer` | `218.8 us` | `78.8 us` | **`2.78×`** | `0.80×` -> **`2.16×`** |
| `Woodbury factor(D+UMU') N=5000 r=64 (4T)` | `wave4` / `faer` | `1,297.4 us` | `599.8 us` | **`2.16×`** | `0.81×` -> **`1.68×`** |
| `Woodbury factor(D+aB'B) N=2000 r=32 (4T)` | `wave4` / `faer` | `100.0 us` | `74.7 us` | **`1.34×`** | `1.20×` -> **`1.51×`** (`22/22` `wave4` wins) |
| `LU factor+solve 256x256 (4T)` | `ecosystem` / `faer` | `334.2 us` | `201.2 us` | **`1.66×`** | `2.26×` -> **`3.78×`** (`1.14×` vs `numpy`) |
| `LU factor+solve 512x512 (4T)` | `eigen` / `faer` | `793.8 / 791.4 us` | `639.7 / 693.9 us` | **`1.24× / 1.14×`** | **`4.94×`** vs Eigen / **`4.91×`** vs `faer` |
| `LU factor+solve 1024x1024 (4T)` | `wave3` / `numpy` | `4.628 / 4.406 ms` | `3.827 / 3.932 ms` | **`1.21× / 1.12×`** | **`3.54×`** vs `faer` / **`1.30×`** vs NumPy |
| `LU factor+solve 1024x1024 (1T)` | `ecosystem` / `numpy` | `12.98 ms` | `12.95 ms` | `1.00×` | `0.999×` -> **`1.03×`** (flipped to 3-run WIN) |

- **`wave4.tsv` clean sweep (`22/22` beat `faer 0.23.2`, Wave 5 -> Wave 6 geomean `1.1302×`):**
  all 10 1T Woodbury rows (`1.03×–2.07×` vs direct `faer`, `300.5×–678.3×` vs
  dense LLT), all 4 4T Woodbury rows (`1.51×–2.16×` vs `faer`), and all 8
  `WeightedOrthogonalProjector` rows (`1.28×–1.88×` vs partitioned `faer` QR,
  `13.59×–31.56×` vs expanded `[E,X]` dense QR) strictly beat `faer 0.23.2`.

## Multi-Operator Composition Benchmarks & Memory Telemetry (`pipelines.tsv`)

New pure-LA Regime 9 suite (`--bench-pipelines-tsv`) exercising repeated
multi-operator loops with shared `Workspace` reuse and outer Rayon parallelism,
alongside worst-case per-thread TLS scratch cap consolidation in
`linearspan-core::arena::tls` (`128 MiB -> 40 MiB` via a shared `<= 16 MiB`
thread-local `Workspace` pool):

| Pipeline workload | Threads | Baseline | LinearSpan | Baseline | Ratio (`base/ls`) |
| --- | ---: | --- | ---: | ---: | ---: |
| `iter_gram_chol_solve 20x (10kx32) shared-ws` | 1 | `faer 0.23.2` | `5.931 ms` | `9.010 ms` | **`1.52×`** |
| `iter_gram_chol_solve 20x (10kx32) shared-ws` | 1 | `linearspan-owned` | `5.806 ms` | `6.981 ms` | **`1.20×`** |
| `woodbury_projector_loop 10x (4k,r=32,B=100,k=10)` | 1 | `faer 0.23.2` | `325.9 us` | `797.2 us` | **`2.45×`** |
| `woodbury_projector_loop 10x (4k,r=32,B=100,k=10)` | 1 | `linearspan-owned` | `322.2 us` | `335.3 us` | **`1.04×`** |
| `outer_4t_mixed_solvers (4Tx10) shared-ws` | 4 | `faer 0.23.2` | `5.689 ms` | `8.379 ms` | **`1.47×`** |
| `outer_4t_mixed_solvers (4Tx10) shared-ws` | 4 | `linearspan-owned` | `5.645 ms` | `7.441 ms` | **`1.32×`** |
| `outer_4t_mixed_solvers (4T vs 1T serial) shared-ws` | 4 | `linearspan-1t` | `6.001 ms` | `21.617 ms` | **`3.60×`** |

- **Process RSS / `VmHWM` telemetry (Linux process status):**
  `peak_rss_kib = 32,628 KiB` (`31.9 MiB`),
  `vm_hwm_before_4t_kib = 28,128 KiB`, `vm_hwm_after_4t_burst_kib = 30,096 KiB`
  (**`vm_hwm_4t_burst_delta_kib = 1,968 KiB` = `1.92 MiB`** across the 4-thread
  mixed-solver burst), `vm_hwm_total_delta_kib = 4,500 KiB` (`4.39 MiB`).
