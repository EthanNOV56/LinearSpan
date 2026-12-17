# LinearSpan Benchmarks & Differential Oracle Report

Measured `--release` accuracy and performance baseline for **LinearSpan `0.1.0`** (`linearspan` +
`linearspan-bench`) against certified **NIST StRD** linear regression benchmarks and **`faer 0.23.2`**.

> **Honesty note:** Every number below is directly measured on the host hardware listed in
> [Test Environment](#test-environment) via `linearspan-bench`. Targets from
> [docs/developer/swarm-mvp-plan.md](developer/swarm-mvp-plan.md) that have not yet been reached
> are called out explicitly with code-level root-cause analysis for Wave 4B (`perf-audit`).

---

## Test Environment

| Property | Value |
| :--- | :--- |
| **CPU** | Intel Core Ultra 9 285H (16 cores, hybrid P/E-core, `x86_64` AVX2 + FMA; no AVX-512) |
| **OS** | Linux (`x86_64`) |
| **Rust Toolchain** | `rustc 1.100.0 (0ef1bc386 2026-11-09)`, MSRV verified on `cargo 1.88.0 (873a06493 2025-05-10)` |
| **Build Profile** | `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`), `RAYON_NUM_THREADS=4` |
| **Baseline Crate** | `faer 0.23.2` (`features = ["std", "linalg", "sparse-linalg", "rayon"]`, quarantined inside `linearspan-bench`) |
| **Local Python SciPy** | Not installed in local `python3` (`3.14.4`); verified against certified NIST StRD + `faer 0.23.2` |
| **Facade Dependency Footprint** | `cargo tree -p linearspan` (default features `dense,sparse,simd`): **0 external dependencies** |

Reproduce locally:

```bash
RAYON_NUM_THREADS=4 cargo run --release -p linearspan-bench -- --oracles
RAYON_NUM_THREADS=4 cargo run --release -p linearspan-bench -- --bench
```

---

## 1. Official NIST StRD Linear Least Squares Oracles (6/6 PASS)

Datasets and 15-digit certified parameters / residual standard deviations (`rstd`) are transcribed
verbatim from the official NIST/ITL StRD `.dat` files (`Norris`, `Pontius`, `Longley`, `Wampler1`,
`Wampler2`, `Filip`). Accuracy is reported in NIST **Log Relative Error (LRE)** base-10 digits
(clamped to `[0.0, 15.0]`, taking the worst-case parameter across all $\beta_j$). For exact
zero-residual polynomials (`Wampler1`, `Wampler2`), the computed residual standard error is reported
directly.

| Dataset | Shape | $\kappa(X_{\text{raw}})$ | $\kappa(X_{\text{eq}})$ | Rank | `ColPivQr` $\beta$ | `ColPivQr` `rstd` | `ThinSvd` $\beta$ | `ThinSvd` `rstd` | `faer` CPQR $\beta$ | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Norris** | `36 x 2` | `8.55e2` | `2.81e0` | `2/2` | `12.36 d` | `14.04 d` | `12.68 d` | `15.00 d` | `13.03 d` | PASS |
| **Pontius** | `40 x 3` | `1.42e13` | `1.93e1` | `3/3` | `11.81 d` | `13.17 d` | `12.17 d` | `13.35 d` | `12.43 d` | PASS |
| **Longley** | `16 x 7` | `4.86e9` | `5.40e4` | `7/7` | `10.92 d` | `12.34 d` | `11.83 d` | `13.06 d` | `10.91 d` | PASS |
| **Wampler1** | `21 x 6` | `6.40e6` | `2.58e3` | `6/6` | `10.06 d` | `1.1e-10` | `9.24 d` | `1.9e-9` | `9.67 d` | PASS |
| **Wampler2** | `21 x 6` | `6.40e6` | `2.58e3` | `6/6` | `13.42 d` | `1.4e-15` | `12.99 d` | `2.1e-14` | `13.14 d` | PASS |
| **Filip** | `82 x 11` | `1.77e15` | `5.50e9` | `11/11` | `8.19 d` | `8.44 d` | `7.39 d` | `10.52 d` | `8.30 d` | PASS |

Key observations:

- **Exact power-of-two column equilibration** drops condition numbers by $3$–$11$ orders of magnitude
  with zero mantissa rounding (`Pontius`: `1.42e13 -> 1.93e1`; `Longley`: `4.86e9 -> 5.40e4`;
  `Filip`: `1.77e15 -> 5.50e9`).
- On **`Wampler1`**, `||y||_2 / |beta_0| = 5.58e6` with $\kappa(X_{\text{eq}}) = 2.58 \times 10^3$
  bounds binary64 $\beta_0$ accuracy near `9–10` digits; LinearSpan `ColPivQr::factor_equilibrated`
  achieves `10.06` certified digits (ahead of `faer` CPQR at `9.67` digits).
- On **`Filip`** (degree-10 raw monomial Vandermonde on $x \in [-8.78, -3.13]$), raw monomial
  equilibration still achieves **`8.19` digits** on all 11 raw $\beta_j$ (`10.52` digits on `rstd`
  via `ThinSvd`), and re-centering to $z = (x - \bar{x}) / s_x$ lowers $\kappa(Z)$ to `1.15e4` and
  recovers `rstd = 3.348010513245443e-3` (**`14.98` certified digits**).

---

## 2. Differential Oracles: `linearspan` vs `faer 0.23.2` (13/13 PASS)

| Oracle Case | Status | Measured Error & Invariants | Tolerance |
| :--- | :---: | :--- | :---: |
| **GEMM** (`64x48 * 48x52`, col/row, `1T==4T`) | PASS | `rel_frob = 0.00e0`, `1T==4T = true` | `1e-13` |
| **SYRK** (`64x96` row) & **`gram_xtwx`** (`200x16`) | PASS | `syrk = 0.00e0`, `xtwx = 1.39e-16`, `bit_sym = true` | `1e-13` |
| **Cholesky** (`n = 96`, `solve` / `inverse` / `log_det`) | PASS | `x = 2.77e-16`, `inv = 5.27e-16`, `logdet = 0.00e0`, `bit_sym = true` | `1e-12` |
| **LU** (`n = 96`, `solve` + `slogdet`) | PASS | `x = 3.27e-16`, `logdet = 3.60e-16`, `sign_ok = true` | `1e-12` |
| **ColPivQr** (`120x40` full & rank-28 deficient) | PASS | `full_beta = 6.56e-16`, `rank = 28`, `||X^T r|| / (||X|| ||y||) = 8.24e-17` | `1e-12` |
| **ThinSvd QR path** (`64x48`) | PASS | `sv = 2.80e-15`, `recon = 2.20e-15`, `ortho = 1.31e-14` | `1e-12` |
| **ThinSvd D&C path** (`160x140`, `1T==4T`) | PASS | `sv = 2.52e-15`, `recon = 2.21e-15`, `ortho = 2.34e-14`, `1T==4T = true` | `1e-12` |
| **SymEig QR path** (`n = 64`) | PASS | `ev = 3.63e-15`, `recon = 3.48e-15`, `ortho = 1.55e-14` | `1e-12` |
| **SymEig Cuppen D&C** (`n = 160`, `1T==4T`) | PASS | `ev = 1.90e-15`, `recon = 2.51e-15`, `ortho = 2.32e-14`, `1T==4T = true` | `1e-12` |
| **GenSymEig** (`n = 64`, $AV = BV\Lambda$) | PASS | `ev = 2.33e-15`, `res = 1.04e-15`, `B_ortho = 1.60e-14` | `1e-12` |
| **RealSchur** (`n = 48`, $Z T Z^\top$ & complex ev) | PASS | `ev = 6.77e-16`, `recon = 4.13e-15`, `ortho = 1.90e-14` | `1e-11` |
| **Banded SPD** (`n = 500` HP + `n = 120` Takahashi) | PASS | `solve = 1.48e-13`, `trace = 3.18e-15` | `1e-11` |
| **SparseCholesky & PCG** (`20x20` 2D grid, `n = 400`) | PASS | `direct = 1.08e-15` (`nnz_L = 3703`), `pcg = 1.92e-13` (`91` iters) | `1e-10` |

---

## 3. Four-Regime `--release` Benchmarks (`linearspan` vs `faer 0.23.2`)

Ratio column shows `faer_median / linearspan_median` (**`> 1.00x` means LinearSpan is faster**;
`< 1.00x` means `faer` is faster). All runs use a brief CPU frequency warm-up before Regime 1 and
report median (min) wall time per operation.

### Regime 1 — Small-Batch Zero-Alloc (`Par::Seq`, warmed `Workspace` / `MemBuffer`)

| Workload | `linearspan` med (min) | `linearspan` GF/s | `faer 0.23` med (min) | `faer 0.23` GF/s | `faer / ls` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cholesky in-place `8x8` (0-alloc) | `482.7 ns` (`477.1 ns`) | `0.35` | `133.4 ns` (`132.1 ns`) | `1.28` | `0.28x` |
| Cholesky factor `8x8` (owned) | `526.6 ns` (`525.8 ns`) | `0.32` | `164.9 ns` (`164.1 ns`) | `1.03` | `0.31x` |
| Cholesky in-place `16x16` (0-alloc) | `1.92 us` (`1.92 us`) | `0.71` | `310.4 ns` (`310.3 ns`) | `4.40` | `0.16x` |
| Cholesky factor `16x16` (owned) | `2.08 us` (`2.07 us`) | `0.66` | `378.0 ns` (`377.9 ns`) | `3.61` | `0.18x` |
| Cholesky in-place `32x32` (0-alloc) | `11.16 us` (`11.10 us`) | `0.98` | `1.12 us` (`1.11 us`) | `9.74` | `0.10x` |
| Cholesky factor `32x32` (owned) | `11.54 us` (`11.52 us`) | `0.95` | `1.21 us` (`1.20 us`) | `9.06` | `0.10x` |
| `SmallQr::solve_ls_into` `20x5` (0-alloc) | `1.53 us` (`1.53 us`) | `0.60` | `451.4 ns` (`451.2 ns`) | `2.03` | `0.29x` |
| `SmallQr` `20x5` vs `faer Mat::qr` | `1.53 us` (`1.53 us`) | `0.60` | `526.5 ns` (`526.1 ns`) | `1.74` | `0.34x` |
| `SmallQr::solve_ls_into` `32x16` (0-alloc) | `26.49 us` (`10.44 us`) | `0.52` | `15.31 us` (`10.25 us`) | `0.89` | `0.58x` |
| `SmallQr` `32x16` vs `faer Mat::qr` | `26.49 us` (`10.44 us`) | `0.52` | `10.90 us` (`10.50 us`) | `1.25` | `0.41x` |
| GEMM `8x8` (0-alloc) | `148.5 ns` (`147.9 ns`) | `6.89` | `31.7 ns` (`31.6 ns`) | `32.33` | `0.21x` |
| SYRK `8x8` (0-alloc, full sym) | `236.7 ns` (`235.1 ns`) | `2.16` | `174.3 ns` (`172.1 ns`) | `2.94` | `0.74x` |
| GEMM `16x16` (0-alloc) | `674.1 ns` (`672.8 ns`) | `12.15` | `143.7 ns` (`143.2 ns`) | `57.00` | `0.21x` |
| SYRK `16x16` (0-alloc, full sym) | `1.08 us` (`1.08 us`) | `3.80` | `333.2 ns` (`331.5 ns`) | `12.29` | `0.31x` |
| GEMM `32x32` (0-alloc) | `2.07 us` (`2.06 us`) | `31.73` | `1.03 us` (`1.02 us`) | `63.80` | `0.50x` |
| SYRK `32x32` (0-alloc, full sym) | `2.61 us` (`2.60 us`) | `12.56` | `1.04 us` (`1.04 us`) | `31.53` | `0.40x` |

### Regime 2 — Tall-Skinny (`50,000 x 20`) & Native Row-Major SYRK (`252 x 1000`)

| Workload | `linearspan` med (min) | `linearspan` GF/s | `faer 0.23` med (min) | `faer 0.23` GF/s | `faer / ls` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gram_xtx` `50k x 20` (`1T`) | `1.58 ms` (`1.56 ms`) | `12.65` | `650.06 us` (`647.50 us`) | `30.77` | `0.41x` |
| `gram_xtwx` `50k x 20` fused (`1T`) | `1.89 ms` (`1.89 ms`) | `10.57` | `1.73 ms` (`1.69 ms`) | `11.59` | `0.91x` |
| `ColPivQr` `50k x 20` vs `faer` CPQR (`1T`) | `27.82 ms` (`27.74 ms`) | `1.44` | `15.09 ms` (`14.93 ms`) | `2.65` | `0.54x` |
| `ColPivQr` `50k x 20` vs `faer` QR (`1T`) | `27.82 ms` (`27.74 ms`) | `1.44` | `8.05 ms` (`8.02 ms`) | `4.97` | `0.29x` |
| SYRK `252 x 1000` row-major (`1T`) | `1.58 ms` (`1.57 ms`) | `40.31` | `949.69 us` (`949.02 us`) | `66.87` | `0.60x` |
| `gram_xtx` `50k x 20` (`4T`) | `1.29 ms` (`1.17 ms`) | `15.46` | `1.19 ms` (`1.16 ms`) | `16.88` | `0.92x` |
| `gram_xtwx` `50k x 20` fused (`4T`) | `1.74 ms` (`1.63 ms`) | `11.49` | `7.21 ms` (`3.41 ms`) | `2.77` | **`4.14x`** |
| `ColPivQr` `50k x 20` vs `faer` CPQR (`4T`) | `27.54 ms` (`26.56 ms`) | `1.45` | `23.34 ms` (`20.09 ms`) | `1.71` | `0.85x` |
| `ColPivQr` `50k x 20` vs `faer` QR (`4T`) | `27.54 ms` (`26.56 ms`) | `1.45` | `42.96 ms` (`35.36 ms`) | `0.93` | **`1.56x`** |
| SYRK `252 x 1000` row-major (`4T`) | `1.62 ms` (`1.52 ms`) | `39.26` | `652.04 us` (`548.91 us`) | `97.39` | `0.40x` |

### Regime 3 — Medium-Large Dense (`N = 128, 256, 512, 1024`)

#### Single-Threaded (`Par::Seq`)

| Workload | `linearspan` med (min) | `linearspan` GF/s | `faer 0.23` med (min) | `faer 0.23` GF/s | `faer / ls` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GEMM `N = 128` | `342.34 us` (`306.96 us`) | `12.25` | `249.32 us` (`247.60 us`) | `16.82` | `0.73x` |
| Cholesky `N = 128` | `373.94 us` (`276.67 us`) | `1.87` | `33.64 us` (`33.23 us`) | `20.78` | `0.09x` |
| LU `N = 128` | `522.60 us` (`519.72 us`) | `2.68` | `62.62 us` (`62.37 us`) | `22.33` | `0.12x` |
| ColPivQr `N = 128` vs `faer` CPQR | `1.39 ms` (`1.38 ms`) | `2.01` | `167.15 us` (`163.96 us`) | `16.73` | `0.12x` |
| SymEig D&C `N = 128` | `4.00 ms` (`3.96 ms`) | — | `2.18 ms` (`1.58 ms`) | — | `0.55x` |
| ThinSvd D&C `N = 128` | `6.44 ms` (`6.39 ms`) | — | `1.61 ms` (`1.58 ms`) | — | `0.25x` |
| GEMM `N = 256` | `777.34 us` (`774.78 us`) | `43.17` | `447.36 us` (`445.05 us`) | `75.01` | `0.58x` |
| Cholesky `N = 256` | `1.04 ms` (`1.03 ms`) | `5.39` | `158.26 us` (`157.40 us`) | `35.34` | `0.15x` |
| LU `N = 256` | `2.21 ms` (`2.21 ms`) | `5.05` | `282.89 us` (`281.01 us`) | `39.54` | `0.13x` |
| ColPivQr `N = 256` vs `faer` CPQR | `4.99 ms` (`4.97 ms`) | `4.48` | `4.39 ms` (`4.33 ms`) | `5.10` | `0.88x` |
| SymEig D&C `N = 256` | `15.79 ms` (`15.77 ms`) | — | `4.62 ms` (`4.60 ms`) | — | `0.29x` |
| ThinSvd D&C `N = 256` | `30.42 ms` (`30.32 ms`) | — | `8.11 ms` (`8.06 ms`) | — | `0.27x` |
| GEMM `N = 512` | `6.06 ms` (`5.99 ms`) | `44.32` | `3.73 ms` (`3.69 ms`) | `71.98` | `0.62x` |
| Cholesky `N = 512` | `7.16 ms` (`7.14 ms`) | `6.25` | `1.04 ms` (`1.04 ms`) | `43.04` | `0.15x` |
| LU `N = 512` | `10.54 ms` (`10.52 ms`) | `8.49` | `1.93 ms` (`1.92 ms`) | `46.41` | `0.18x` |
| ColPivQr `N = 512` vs `faer` CPQR | `24.11 ms` (`24.06 ms`) | `7.42` | `20.56 ms` (`20.39 ms`) | `8.70` | `0.85x` |
| SymEig D&C `N = 512` | `89.46 ms` (`89.10 ms`) | — | `22.31 ms` (`22.30 ms`) | — | `0.25x` |
| ThinSvd D&C `N = 512` | `176.91 ms` (`176.22 ms`) | — | `45.93 ms` (`45.80 ms`) | — | `0.26x` |
| GEMM `N = 1024` | `52.40 ms` (`52.18 ms`) | `40.98` | `32.11 ms` (`31.31 ms`) | `66.88` | `0.61x` |
| Cholesky `N = 1024` | `51.52 ms` (`51.02 ms`) | `6.95` | `8.38 ms` (`8.36 ms`) | `42.73` | `0.16x` |
| LU `N = 1024` | `58.67 ms` (`58.64 ms`) | `12.20` | `14.23 ms` (`14.18 ms`) | `50.32` | `0.24x` |
| ColPivQr `N = 1024` vs `faer` CPQR | `121.11 ms` (`120.43 ms`) | `11.82` | `122.95 ms` (`122.49 ms`) | `11.64` | **`1.02x`** |
| ColPivQr `N = 1024` vs `faer` QR | `121.11 ms` (`120.43 ms`) | `11.82` | `29.32 ms` (`29.29 ms`) | `48.83` | `0.24x` |
| SymEig D&C `N = 1024` | `592.40 ms` (`590.61 ms`) | — | `135.61 ms` (`134.43 ms`) | — | `0.23x` |
| ThinSvd D&C `N = 1024` | `1.175 s` (`1.169 s`) | — | `333.49 ms` (`332.26 ms`) | — | `0.28x` |

#### Multi-Threaded (`Par::Threads(4)`, `RAYON_NUM_THREADS=4`)

| Workload | `linearspan` med (min) | `linearspan` GF/s | `faer 0.23` med (min) | `faer 0.23` GF/s | `faer / ls` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GEMM `N = 128` | `259.77 us` (`238.36 us`) | `16.15` | `81.98 us` (`57.44 us`) | `51.16` | `0.32x` |
| Cholesky `N = 128` | `550.64 us` (`472.97 us`) | `1.27` | `182.01 us` (`175.21 us`) | `3.84` | `0.33x` |
| LU `N = 128` | `1.64 ms` (`1.26 ms`) | `0.85` | `504.91 us` (`429.26 us`) | `2.77` | `0.31x` |
| ColPivQr `N = 128` vs `faer` CPQR | `2.93 ms` (`2.71 ms`) | `0.95` | `1.55 ms` (`1.41 ms`) | `1.81` | `0.53x` |
| SymEig D&C `N = 128` | `7.63 ms` (`6.54 ms`) | — | `2.09 ms` (`2.08 ms`) | — | `0.27x` |
| ThinSvd D&C `N = 128` | `12.35 ms` (`11.85 ms`) | — | `6.01 ms` (`5.75 ms`) | — | `0.49x` |
| GEMM `N = 256` | `1.34 ms` (`1.12 ms`) | `25.05` | `503.92 us` (`458.91 us`) | `66.59` | `0.38x` |
| Cholesky `N = 256` | `4.06 ms` (`3.97 ms`) | `1.38` | `1.09 ms` (`986.27 us`) | `5.11` | `0.27x` |
| LU `N = 256` | `8.47 ms` (`6.30 ms`) | `1.32` | `2.59 ms` (`2.32 ms`) | `4.33` | `0.31x` |
| ColPivQr `N = 256` vs `faer` CPQR | `9.09 ms` (`8.87 ms`) | `2.46` | `3.78 ms` (`3.47 ms`) | `5.92` | `0.42x` |
| SymEig D&C `N = 256` | `27.53 ms` (`27.11 ms`) | — | `11.38 ms` (`10.22 ms`) | — | `0.41x` |
| ThinSvd D&C `N = 256` | `47.10 ms` (`44.35 ms`) | — | `21.78 ms` (`15.46 ms`) | — | `0.46x` |
| GEMM `N = 512` | `3.70 ms` (`2.35 ms`) | `72.62` | `1.24 ms` (`1.19 ms`) | `215.61` | `0.34x` |
| Cholesky `N = 512` | `12.70 ms` (`10.65 ms`) | `3.52` | `1.32 ms` (`1.22 ms`) | `33.90` | `0.10x` |
| LU `N = 512` | `17.87 ms` (`15.48 ms`) | `5.01` | `3.54 ms` (`3.15 ms`) | `25.27` | `0.20x` |
| ColPivQr `N = 512` vs `faer` CPQR | `39.52 ms` (`39.25 ms`) | `4.53` | `15.39 ms` (`15.12 ms`) | `11.62` | `0.39x` |
| SymEig D&C `N = 512` | `118.36 ms` (`117.31 ms`) | — | `40.55 ms` (`38.73 ms`) | — | `0.34x` |
| ThinSvd D&C `N = 512` | `242.01 ms` (`230.53 ms`) | — | `62.69 ms` (`57.19 ms`) | — | `0.26x` |
| GEMM `N = 1024` | `13.39 ms` (`13.34 ms`) | **`160.39`** | `10.08 ms` (`10.04 ms`) | `213.06` | **`0.75x`** |
| Cholesky `N = 1024` | `63.50 ms` (`57.51 ms`) | `5.64` | `10.58 ms` (`9.68 ms`) | `33.83` | `0.17x` |
| LU `N = 1024` | `95.02 ms` (`94.28 ms`) | `7.53` | `15.30 ms` (`13.62 ms`) | `46.80` | `0.16x` |
| ColPivQr `N = 1024` vs `faer` CPQR | `133.45 ms` (`130.76 ms`) | `10.73` | `108.14 ms` (`73.24 ms`) | `13.24` | `0.81x` |
| SymEig D&C `N = 1024` | `630.43 ms` (`612.74 ms`) | — | `102.29 ms` (`88.88 ms`) | — | `0.16x` |
| ThinSvd D&C `N = 1024` | `1.522 s` (`1.148 s`) | — | `420.63 ms` (`400.31 ms`) | — | `0.28x` |

### Regime 4 — Sparse & Banded SPD (`Par::Seq`)

| Workload | `linearspan` med (min) | `faer 0.23` med (min) | `faer / ls` |
| :--- | :---: | :---: | :---: |
| HP Filter `n = 100,000, b = 2` Banded Cholesky + Solve vs `faer sp_cholesky` | `3.08 ms` (`2.98 ms`) | `16.50 ms` (`15.60 ms`) | **`5.36x`** |
| HP Filter `n = 100,000, b = 2` Takahashi `tr(A^-1)` | `1.51 ms` (`1.50 ms`) | *(no direct `faer` API)* | — |
| 2D Grid `50 x 50` (`n = 2,500`) AMD ordering only | `465.72 us` (`456.20 us`) | *(bundled in `sp_cholesky`)* | — |
| 2D Grid `50 x 50` (`nnz(A)=12,300`, `nnz(L)=34,992`) SparseChol + Solve | `1.39 ms` (`1.37 ms`) | `917.33 us` (`913.31 us`) | `0.66x` |
| 2D Grid `50 x 50` SparseChol solve only | `86.09 us` (`85.88 us`) | `26.32 us` (`26.21 us`) | `0.31x` |
| 2D Grid `50 x 50` Jacobi-PCG (`208` iters, `tol = 1e-10`) vs `faer` direct | `7.04 ms` (`7.03 ms`) | `917.33 us` (`913.31 us`) | `0.13x` |

---

## 4. Honest Bottleneck Diagnosis for Wave 4B (`perf-audit`)

Where LinearSpan already meets or beats `faer 0.23`:

- **Dedicated banded SPD + Takahashi trace (`5.36x` faster)**: `O(n b^2)` banded Cholesky factors
  and solves `n = 100,000, b = 2` in `3.08 ms` (`1.51 ms` for `tr(A^-1)`) vs `16.50 ms` for general
  sparse Cholesky.
- **Fused weighted Gram (`4.14x` faster at 4T, `0.91x` at 1T, `0` `n x p` allocation)**: avoids
  materializing the `50,000 x 20` `W X` temporary entirely.
- **Large GEMM scaling (`160.39 GF/s` at 4T, `3.91x` scaling over 1T)** and **`ColPivQr N = 1024`
  (`1.02x` vs `faer` CPQR)**.
- **Pure-safe `#![forbid(unsafe_code)]` Simplicial SparseCholesky (`0.66x` of `faer` supernodal)**.

Concrete root causes behind every shortfall relative to Wave 4 targets (ranked by impact):

1. **Blocked Cholesky (`0.09x–0.16x`, only `6.95 GF/s` at `N = 1024` vs `41 GF/s` GEMM):**
   - `crates/linearspan-dense/src/cholesky.rs` calls `syrk_into` on `a22` on every `nb = 48` panel
     step; `syrk_avx2` executes `mirror_lower_to_upper` (strided scalar writes across the upper
     triangle that Cholesky never reads) on every step, and writes tiles through
     `commit_tile_rect_8x6` Fast Path 1b (`submatrix_mut` per column inside the `8x6` epilogue).
   - `trsm_lower_t_right_in_place` transposes column-major `a21` into a row-major `48 x rem` view,
     hitting the unvectorized triple-nested scalar loop in `trsm_lower_unblocked` (`blas3/trsm.rs`).
   - **Remediation:** add an internal `syrk_lower_no_mirror_into` path for Cholesky, vectorize
     strided `C` epilogue without per-column `submatrix_mut`, and vectorize row-major `trsm` panels.
2. **Blocked LU (`0.12x–0.24x` at 1T, `0.16x` at 4T):**
   - `crates/linearspan-dense/src/lu.rs` slices `U12` into `cb <= 48` stack tiles and invokes
     `gemm_into` up to `~20` times per panel step (`~220` calls total at `N = 1024`), re-packing
     `L21` every strip and triggering ~220 Rayon barriers under `Par::Threads(4)`.
   - **Remediation:** stage `U12` once per panel step in `Workspace` (`kb * rem` `f64`s) and run a
     single full-width `gemm_into` Schur update.
3. **Rayon barrier overhead on small panels under explicit `Par::Threads(4)`:**
   - `resolve_blis_par_slabs` (`crates/linearspan-blas/src/simd/packing.rs`) applies FLOP gating
     only to `Par::Auto`, not `Par::Threads(k)`, so panel updates (`k = 32..48`) inside Cholesky,
     LU, QR, SymEig, and ThinSvd spawn 4 Rayon slabs even when work is `< 10 us`.
   - **Remediation:** gate `Par::Threads(k)` with a minimum FLOP floor per slab (e.g. `>= 1e6`
     FMAs) inside BLIS dispatch so small trailing updates stay inline with zero barrier cost.
4. **Missing AVX2+FMA Level-2 BLAS (`gemv` / `symv` / `ger`) & direct micro-GEMM (`<= 16x16`):**
   - `SymEig` (`0.23x–0.55x`), `ThinSvd` (`0.25x–0.28x`), `ColPivQr 50k x 20` (`0.54x`), `SmallQr`
     (`0.29x–0.58x`), and small Cholesky (`0.10x–0.28x`) spend the majority of their time in pure
     scalar `symv`/`gemv`/Householder/unblocked loops rather than AVX2+FMA kernels.
   - `GEMM 8x8` (`0.21x`) and `16x16` (`0.21x`) still copy into stack micro-panels (`pack_a_micro_8`
     / `pack_b_micro_6`) instead of a direct register-tiled load path like `faer`'s `nano-gemm`.
   - Single-threaded BLIS GEMM (`41–44 GF/s` vs `faer` `67–75 GF/s`, `0.60x`) can close the gap
     via 4x `K`-loop unrolling, software prefetching on `A`/`B` panels, and eliminating per-column
     `MatMut::submatrix_mut` overhead on strided views.
