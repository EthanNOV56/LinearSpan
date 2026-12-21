# Post-0.1.4 Wave 1 Verification Snapshot (`7602988a8813`)

Quiet-machine provenance snapshot comparing pre-Wave-1 (`bf7bb75c6fda`) against
post-Wave-1 (`7602988a8813`) on identical hardware (`Intel(R) Core(TM) Ultra 9 285H`,
`x86_64`, AVX2+FMA, `RAYON_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, pinned via
`taskset -c 0-3` for `v014`/`coverage`/`scipy_ecosystem` and `taskset -c 2` for
`sweeps` and 1T ecosystem workers).

## Oracle & Coverage Gates

- **Policy & Coverage (`tools/check_policy.py`):** PASS `7/7` (`311/311` live
  oracle coverage, `311/311` benchmark coverage, `0` tracked gaps, max prod LOC
  `1507 <= 1550`).
- **Rust Oracles (`--oracles`):** ALL PASS — NIST StRD `6/6`, `faer 0.23.2`
  differential `13/13`, full API coverage `13/13`, AMD `0.2.2` `4/4`.
- **SciPy & Analytic Oracles (`--scipy`):** ALL PASS — NumPy/SciPy `65/65`,
  Analytic/exact `24/24`.
- **Miri (`linearspan-core` + `linearspan-blas`):** PASS on L0/L1 head `f53e61b`
  (`just miri` strict-provenance `94 + 126` tests; `just miri-avx2` `+avx2,+fma`
  `126` tests; `7602988` touches only `#![forbid(unsafe_code)]` L2 `linearspan-dense`).

## Before-vs-After `--diff` Summary (`bf7bb75c6fda` -> `7602988a8813`)

- **`v014.tsv`:** `46` matched, `43` faster, `3` unchanged, **`0` regressions**,
  geometric mean speedup **`1.6049×`** (best: `14.15×` on `RealSchur N=256`).
- **`sweeps.tsv`:** `63` matched, `57` faster, `6` unchanged, **`0` regressions**,
  `2` added (`[3b/6 numeric-only]` `refactor_into`), geometric mean speedup
  **`1.1809×`** (best: `3.07×` on 3D Poisson `N=1000` `solve(K=16)`).

| Workload | Baseline | Before (`bf7bb75`) | After (`7602988`) | Speedup | Ratio vs Baseline (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `RealSchur N=64` | `faer 0.23.2` | `5.203 ms` | `0.502 ms` | **`10.36×`** | `0.37×` -> **`3.42×`** |
| `RealSchur N=256` | `faer 0.23.2` | `292.22 ms` | `20.66 ms` | **`14.15×`** | `0.09×` -> **`1.20×`** |
| `trsm_lower_t_right N=128` | `faer 0.23.2` | `327.46 us` | `37.47 us` | **`8.74×`** | `0.14×` -> **`1.08×`** |
| `trsm_lower_t_right N=256` | `faer 0.23.2` | `1.570 ms` | `272.05 us` | **`5.77×`** | `0.22×` -> **`1.12×`** |
| `trsm_lower_t_right N=512` | `faer 0.23.2` | `8.407 ms` | `2.052 ms` | **`4.10×`** | `0.38×` -> **`1.32×`** |
| `trmm_lower_t_right N=256` | `faer 0.23.2` | `810.10 us` | `280.26 us` | **`2.89×`** | `0.40×` -> **`1.05×`** |
| `trmm_lower_t_right N=512` | `faer 0.23.2` | `7.259 ms` | `2.134 ms` | **`3.40×`** | `0.46×` -> **`1.24×`** |
| `trsm_lower_left N=256` | `faer 0.23.2` | `673.33 us` | `296.52 us` | **`2.27×`** | `0.50×` -> **`1.00×`** |
| `trsm_lower_left N=512` | `faer 0.23.2` | `4.215 ms` | `2.278 ms` | **`1.85×`** | `0.68×` -> **`1.09×`** |
| `trmm_lower_left N=512` | `faer 0.23.2` | `5.850 ms` | `2.232 ms` | **`2.62×`** | `0.45×` -> **`0.93×`** |
| `GenSymEig N=256` | `faer 0.23.2` | `7.272 ms` | `5.042 ms` | **`1.44×`** | `0.88×` -> **`1.12×`** |
| `SymEig nearest_psd N=256` | `faer 0.23.2` | `8.418 ms` | `3.535 ms` | **`2.38×`** | `0.72×` -> **`1.50×`** |
| `3D Poisson N=1000 solve(K=16)` | `faer 0.23.2` | `291.83 us` | `95.12 us` | **`3.07×`** | `0.75×` -> **`2.10×`** |
| `3D Poisson N=4096 solve(K=16)` | `faer 0.23.2` | `2.088 ms` | `742.06 us` | **`2.81×`** | `0.67×` -> **`1.75×`** |

## New Sparse Primitives & SciPy Ecosystem Highlights (`7602988a8813`)

- **3-Phase `refactor_into` (`sweeps.tsv`):** 3D Poisson `N=1000` numeric-only
  `355.16 us` vs `faer` `592.73 us` (**`1.67×` faster**, `2.24×` faster than
  one-shot `factor` `796.83 us`); `N=4096` `4.764 ms` (`1.46×` faster than
  one-shot `factor` `6.975 ms`).
- **Takahashi `SelInv` (`coverage.tsv`):** 12×12 2D grid 4-op bundle
  (`selected_inverse_into` + `inverse_diag_into` + `sparse_spd_trace_ainv_b`)
  `66.93 us` vs `faer` single dense LLT inverse `119.01 us` (**`1.78×` faster**).
- **SciPy Ecosystem Suite (`scipy_ecosystem.tsv`, 1 run diagnostic):**
  `39/51` wins, `0` validation failures — including `SymEig 512x512` 4T
  `7.60 ms` (**`2.28×` faster** than `scipy-evr`) / `7.86 ms` (**`1.26×` faster**
  than `scipy-evd`), `SymEig nearest_psd 256x256` `3.59 ms` (**`1.30×` faster**
  than `scipy-eigh-psd`), and `RealSchur 64x64` `531 us` (**`1.19×` faster**
  than `scipy-schur`; `RealSchur 256x256` `20.84 ms` = `0.82×` vs `scipy-schur`).
