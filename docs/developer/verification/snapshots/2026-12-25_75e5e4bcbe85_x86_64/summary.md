# Post-0.1.4 Wave 2 Verification Snapshot (`75e5e4bcbe85`)

Quiet-machine provenance snapshot comparing archived Wave 1 (`7602988a8813`,
`2026-12-21`) against post-Wave-2 (`75e5e4bcbe85`, `2026-12-25`) on identical
hardware (`Intel(R) Core(TM) Ultra 9 285H`, `x86_64`, AVX2+FMA,
`RAYON_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3`
for `v014`/`coverage`/`bench`/`scipy_ecosystem` and `taskset -c 2` for `sweeps`
and 1T ecosystem workers; note `os_kernel` updated from `Linux 7.0.0-48-generic`
to `Linux 7.0.0-56-generic` as recorded in `metadata.json` and flagged by
`tools/compare_benchmarks.py --diff`).

## Oracle, Miri & Coverage Gates

- **Policy & Coverage (`tools/check_policy.py`):** PASS `7/7` (`320/320` live
  oracle coverage, `320/320` benchmark coverage, `0` tracked gaps, `6` audited
  `unsafe` files, `172` `.rs` files, max prod LOC `1522 <= 1550`, hygiene clean
  across `282` files).
- **CI, MSRV & Scalar Fallback:** `just ci` (`fmt`, `clippy -D warnings`,
  `policy`, `cargo-deny`, `doc-check`, `cargo check`, `just msrv` `+1.88`, full
  workspace `cargo test` + doctests + `73/73` Python tool tests) and
  `just lint-no-simd` ALL PASS; `verify-aarch64` CI job and 10-test
  `simd_parity` matrix (`0..=65` tails, unaligned/strided/extreme/IEEE-754)
  added and passing under both default `simd` and `--no-default-features`.
- **Miri (`linearspan-core` + `linearspan-blas`):** `just miri`
  (`-Zmiri-strict-provenance`: `94` core + `zero_alloc_arena` + `129` blas) and
  `just miri-avx2` (`+avx2,+fma`: `129/129` blas incl. new `x86_avx2_eft` and
  `x86_avx2_small`) BOTH PASS.
- **Rust Oracles (`--oracles`):** ALL PASS — NIST StRD `6/6`, `faer 0.23.2`
  differential `13/13`, full API coverage `13/13`, AMD `0.2.2` `4/4`.
- **SciPy & Analytic Oracles (`--scipy`):** ALL PASS — NumPy/SciPy `72/72`
  (incl. 7 new TSQR `2100x20`, `tpqrt` `168x40`, and `ColPivQr` compact-WY
  checks at `2.9e-16..3.3e-15`), Analytic/exact `24/24`.

## Wave 1 -> Wave 2 `--diff` Summary (`7602988a8813` -> `75e5e4bcbe85`)

- **`v014.tsv`:** `46` matched, `24` faster, `22` unchanged, **`0` regressions**,
  `6` added (TSQR / `tpqrt` / `ColPivQr` WY), geometric mean speedup
  **`1.9315×`** (best: **`94.52×`** on `Durbin Toeplitz N=1000`).
- **`scipy_ecosystem.tsv`:** `51` matched, `15` faster, `34` unchanged, `2`
  single-run 4T median variances (`SymEig 128` still `1.46×` faster than
  `scipy-evr` / `1.27×` vs `scipy-evd`; `Least squares 50kx20` still `1.38×` vs
  `scipy-gelsy` / `1.55×` vs `scipy-gelsd`), geometric mean speedup
  **`1.5866×`**. Diagnostic scoreboard jumped from **`39/51`** to **`48/51`
  wins** (`0` validation failures; all 9 Toeplitz/Durbin/SpMV/SpMM deficits
  flipped to wins).
- **`sweeps.tsv`:** `65` matched, `23` faster, `36` unchanged, `6` variances
  above `1.05×` (`GEMM N=4/8/16`, `GEMM (10000x16)*(16x16)`, and 3D Poisson
  `solve(K=16)` — all 6 remain wins over `faer` at `1.13×–1.91×`), geometric
  mean speedup **`1.0351×`**.

| Workload | Suite / Baseline | Wave 1 (`7602988`) | Wave 2 (`75e5e4b`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Symmetric Toeplitz n=100` | `scipy-toeplitz` | `55.00 us` | `2.99 us` | **`18.38×`** | `0.31×` -> **`5.60×`** |
| `Durbin Toeplitz n=100` | `scipy-toeplitz-durbin` | `48.28 us` | `2.00 us` | **`24.12×`** | `0.34×` -> **`8.17×`** |
| `Symmetric Toeplitz n=300` | `scipy-toeplitz` | `420.69 us` | `14.87 us` | **`28.29×`** | `0.20×` -> **`5.55×`** |
| `Durbin Toeplitz n=300` | `scipy-toeplitz-durbin` | `360.20 us` | `9.02 us` | **`39.92×`** | `0.23×` -> **`9.12×`** |
| `Symmetric Toeplitz n=1000` | `scipy-toeplitz` | `4.289 ms` | `151.79 us` | **`28.26×`** | `0.19×` -> **`5.46×`** |
| `Durbin Toeplitz n=1000` | `scipy-toeplitz-durbin` | `3.710 ms` | `71.95 us` | **`51.57×`** | `0.22×` -> **`11.47×`** |
| `Durbin Toeplitz N=1000 (v014)` | `faer` dense LLT | `3.722 ms` | `39.38 us` | **`94.52×`** | `1.63×` -> **`139.11×`** |
| `Grid 50x50 spmv_csr` | `scipy-spmv` | `5.72 us` | `4.09 us` | **`1.40×`** | `1.04×` -> **`1.45×`** |
| `Grid 100x100 spmv_csr` | `scipy-spmv` | `22.55 us` | `16.47 us` | **`1.37×`** | `0.83×` -> **`1.14×`** |
| `Grid 50x50 spmm_csr K=16` | `scipy-spmm` | `41.82 us` | `16.05 us` | **`2.61×`** | `0.89×` -> **`2.34×`** |
| `Grid 100x100 spmm_csr K=16` | `scipy-spmm` | `175.84 us` | `77.42 us` | **`2.27×`** | `0.80×` -> **`1.82×`** |
| `Grid 50x50 Jacobi-CG (owned)` | `scipy-cg` | `1.040 ms` | `816.55 us` | **`1.27×`** | `2.20×` -> **`2.80×`** |
| `Grid 50x50 matrix-free CG` | `jacobi-pcg-proxy` | `2.170 ms` | `1.315 ms` | **`1.65×`** | `0.77×` -> **`1.28×`** |
| `mat_add_into N=256` | `faer 0.23.2` | `41.94 us` | `14.88 us` | **`2.82×`** | `0.55×` -> **`1.46×`** |
| `mat_axpy_in_place N=256` | `faer 0.23.2` | `36.37 us` | `13.47 us` | **`2.70×`** | `0.52×` -> **`1.33×`** |
| `mat_add_into N=1024` | `faer 0.23.2` | `1.386 ms` | `924.44 us` | **`1.50×`** | `0.54×` -> **`0.77×`** |
| `mat_axpy_in_place N=1024` | `faer 0.23.2` | `1.210 ms` | `678.81 us` | **`1.78×`** | `0.45×` -> **`0.72×`** |
| `compensated_dot n=4099` | `faer` uncomp dot | `2.869 us` | `0.973 us` | **`2.95×`** | `0.12×` -> **`0.34×`** |
| `GEMM N=12 / N=31 / N=33` | `faer 0.23.2` | `110 / 1396 / 1578 ns` | `82 / 996 / 1158 ns` | **`1.34–1.40×`** | `0.71–0.78×` -> **`0.94–1.00×`** |
| `GEMM N=63 / N=65` | `faer 0.23.2` | `8.13 / 9.20 us` | `7.53 / 8.46 us` | **`1.08–1.09×`** | `0.88–0.90×` -> **`0.94–0.96×`** |
| `GEMM N=64 CFC / FCC / FCF` | `faer 0.23.2` | `8.53 / 8.92 / 8.68 us` | `7.84 / 8.04 / 8.06 us` | **`1.08–1.11×`** | `0.84–0.93×` -> **`0.92–1.01×`** |
| `UnpivotedQr 100x500` | `faer 0.23.2` | `390.44 us` | `360.83 us` | **`1.08×`** | `0.95×` -> **`1.03×`** |

## New TSQR, `*tpqrt`, `ColPivQr` WY & Layout Highlights (`75e5e4bcbe85`)

- **Deterministic Fixed-Tree TSQR (`bench.tsv` & `v014.tsv`, `0`-ULP `1T == 2T == 4T`):**
  - `Unpivoted QR 50,000x20`: `1T` `4.317 ms` (**`1.79×`** vs `faer` `7.709 ms`);
    `4T` **`1.957 ms`** (min `1.765 ms`, **`+2.21×` 4T speedup over 1T**,
    **`6.65×` faster than `faer` `13.015 ms`** — flipped from negative 4T scaling).
  - `UnpivotedQr 100,000x32`: `1T` `16.33 ms` (**`1.69×`** vs `faer` `27.55 ms`);
    `4T` **`10.43 ms`** (min `6.20 ms`, **`4.29×` faster than `faer` `44.73 ms`**).
- **Blocked `*tpqrt` & Compact-WY `ColPivQr` (`v014.tsv`):**
  - `merge_triangular_qr N=64`: `34.13 us` (**`2.81×`** vs `faer` `95.82 us`);
    `N=128`: `167.64 us` (**`2.20×`** vs `faer` `368.74 us`).
  - `update_triangular_qr_panel 512x64`: `184.72 us` (**`1.99×`** vs `faer` `367.57 us`).
  - `ColPivQr apply_qt_left 2048x32x8`: `79.04 us` (zero-alloc compact-WY apply).
- **GEMM Layout Sweeps (`sweeps.tsv`):** `N=64` wins `4/8` C/F triples vs `faer`
  (`CCC`, `FFF`, `CFC`, `CFF`); `N=256` wins **`8/8`** C/F triples vs `faer`
  (`1.01×–1.26×`).
- **Regime 6 Coverage (`coverage.tsv`):** All `25` API coverage workloads pass
  validation (`320/320` live oracle and benchmark coverage).
