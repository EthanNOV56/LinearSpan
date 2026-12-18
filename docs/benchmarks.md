# LinearSpan performance and numerical accuracy

## Current comparison protocol

The [case list](../tools/benchmark_cases.tsv) has 130 required pairs and 11
one-sided observations in the full suite. The small suite has 20 pairs.
Each pair uses the same input and iteration count on both sides.
[Sample order](../crates/linearspan-bench/src/timing.rs) alternates between
LinearSpan first and baseline first, including warm-up rounds. The TSV
records the baseline and version, validation status, warm-up count,
calls per batch and chronological integer nanoseconds for whole timed
batches. The comparison tool recomputes per-call minima and medians and
rejects mismatched versions or sample plans.

- [QR](../crates/linearspan-bench/src/qr_cases.rs) uses four designs.
  The unmodified input compares adaptive factorization with faer CPQR.
  A zero first column triggers pivoting at the initial screen. A nonzero
  duplicate of the first column at the end also forces pivoting, after
  attempting an ordered factorization. Both comparisons include the work
  before pivoting and check the dependent solve. The ordered comparison
  uses a perturbed diagonal with singular values in [0.5, 4.5]. It checks
  that the input order survives and compares with faer unpivoted QR.
  Each design checks the permutation, rank and Gram identity. The separate
  unpivoted timing on the unmodified design is a diagnostic.
- [Grid](../crates/linearspan-bench/src/grid_reference.rs) ordering includes
  symbolic fill on both sides. Independent elimination-tree walks check the
  strict lower count for each permutation. The Jacobi-PCG proxy rebuilds
  the preconditioner and checks symmetry. Both solves start at zero, allow
  2,000 steps and must meet a recomputed relative residual of 1e-10.
- [HP filtering](../crates/linearspan-bench/src/hp_reference.rs) uses a
  pentadiagonal LDLᵀ reference for factor-and-solve, repeated solve and
  two selected-inverse traces. The general CSC solve is an observation.
  The HP and PCG proxies are independent local algorithms for ordinary
  scales. Direct comparisons with application implementations remain open.

- [Small QR](../crates/linearspan-bench/src/batch_qr.rs) includes 10,000
  distinct row-major 20 × 5 problems. Both implementations retain the
  coefficients. Validation includes the least-squares stationarity residual.
- [ArborSum](../crates/linearspan-bench/src/arbor_bench.rs) covers packed
  and padded tiles with optional widening, short and long `f32` dot
  products, and packed and strided CSR scores with seven outputs.
- [alfa.rs](../crates/linearspan-bench/src/alfa_bench.rs) compares the
  Newton step for 32 and 128 variables, accumulating a Gram matrix, and
  projecting 100,000 distinct responses with and without building the
  weighted basis each time. Both application suites use local proxies.
  The separate 252 × 1,000 risk fixture forms the full 1,000 × 1,000
  matrix `diag(d) + BᵀB / 251` from row-major data.

[Output checks](../crates/linearspan-bench/src/timing_checks.rs) run outside
the timers. Passing a validation check on one fixture says nothing about
timing on other inputs. The [release criteria](developer/release-readiness.md)
also require independent numerical, memory and caller evidence.

## Ecosystem comparisons

The [separate catalog](../tools/ecosystem_plan.py) defines 206 required pairs,
including 41 from [upstream properties](developer/upstream-regressions.md#timed-counterparts).
The unpublished `linearspan-bench` crate pins faer 0.23.2, nalgebra 0.34.2
and ndarray 0.17.2. Its Python driver reports NumPy and the linked BLAS
version. No published crate links any of them. The tests derived from
[upstream properties](developer/upstream-regressions.md) run with the Rust
facade on its own.

| Contract | Included baselines |
| --- | --- |
| Dot, GEMV, GEMM, Gram, weighted Gram and risk | faer, ndarray, nalgebra and NumPy |
| Owned Cholesky, LU solve, least squares, symmetric eigensystem and thin SVD | faer, nalgebra and NumPy |
| Conditioned norm inputs | faer, ndarray dot then square root, nalgebra and NumPy |
| Reused Cholesky solves and inverses | faer and nalgebra |
| Four requested threads for larger problems | faer and NumPy |

All Gram inputs with skipped entries include their physical padding. The
pinned faer release has no safe constructor for the skipped-column view.
That comparison omits faer. NumPy's general-stride product can round the
two triangles differently, so its timing includes mirroring one triangle.
The same rule applies to nalgebra's inverse. The prepared solve copies an
immutable right-hand side into reusable storage when the API consumes it.

BLAS operations reuse output storage. Weighted Gram allows a reusable
weighted design for the baselines and charges each multiplication by the
weights. Factorizations start with immutable input and include work to
acquire an owned factor or solution. The full-column-rank least-squares
cases require a solution, allowing different algorithms. The NumPy path
includes Python dispatch and records a separate no-op loop cost. A tiny
matrix measures that public call path as well as arithmetic.

The [driver](../tools/benchmark_ecosystem.py) generates each binary64
fixture once from a fixed PCG64 seed. Rust workers receive its physical
bytes. A separate NumPy process verifies regenerated bytes by SHA-256.
On one thread the pair alternates after each timed batch. For four
requested threads, each side runs in a separate process that exits
before the next one starts. The order is A, B, B, A. Each block warms
once, avoiding a competing thread pool that spins after a BLAS call.
Startup, data transfer and result extraction stay outside all timers.
`--profile` additionally samples Linux scheduler time outside the timed
runs. CPU time includes spinning and cannot establish useful scaling.

The [untimed checks](../tools/ecosystem_validation.py) require finite
results and normalized errors at most 1e-12 for dense comparisons. They check symmetry bit for
bit and recompute selected dot products with `math.fsum`. Eigensystems
and SVD must pass both relative Frobenius reconstruction and orthogonality
checks. An invalid result keeps both sample series and records the failing
side. It contributes no speed ratio and prevents a passing comparison.
The driver finishes the suite and returns status 3 on numerical failures.

## SciPy solver comparisons

`just bench-ecosystem --scipy` runs 30 separate pairs. The ordinary ecosystem
suite requires only NumPy. The specialist suite imports SciPy in the Python
workers and records its version, BLAS, LAPACK and NumPy in the TSV. The
[adapters](../tools/scipy_benchmark.py) keep driver IDs separate. Two calls
linked to the same library can share the underlying numerical code.

| Problem | Driver or method | Matched result |
| --- | --- | --- |
| Cholesky at 128 and 512 | POTRF | Lower factor |
| Symmetric eigenproblem at 128 and 512 | EVR and EVD | Eigenvalues and orthonormal basis |
| Thin SVD at 128 and 512 | GESDD and GESVD | Both thin bases and singular values |
| Least squares at 50,000 × 20 | GELSY and GELSD | Full-column-rank fit |
| Five responses at order 35 | POTRS | Solve with a retained factor |
| SPD banded system at order 100,000 | PBTRF with PBTRS and PBTRS alone | New solution with fresh and retained factors |
| Shifted 50 × 50 grid | SuperLU and Jacobi-preconditioned CG | Direct and iterative solutions, separately |
| Discrete Lyapunov equation | Bilinear transform | Symmetric solution for a nilpotent shift |

The first four rows use both thread budgets. The remaining rows use one
thread. The banded comparison stores the three lower bands of
`I + 1600 DᵀD` in consecutive strips. Its independent check applies
the second difference `D` and its transpose directly. The grid uses the
undirected graph Laplacian plus `0.05 I`. Both workers build compressed
columns from this rule before timing. The direct comparison includes
factorization and solve. LinearSpan uses sparse Cholesky and SciPy uses
general sparse LU. Both CG calls start at zero and build a Jacobi
preconditioner within the timer. The iteration limit is 2,000. A separate
stencil application checks the exact problem being solved. The relative
residual limits are 1e-11 for banded SPD, 1e-12 for the direct sparse
solve and 1e-10 for CG. The Lyapunov shift terminates after 32 powers,
giving an independent finite sum for the solution.

## Historical results

**2026-12-18 · Earlier pre-release measurements.** The full suite recorded 27 consistent wins
in 74 paired workloads against faer 0.23.2. On 47 workloads at least one run
tied or lost. Another 15 measurements have only one implementation. The
[release criteria](developer/release-readiness.md) remain open.

Small matrix multiplication showed the clearest improvement. In five runs
on each of two different core types, the 8, 16 and 32 square GEMM and SYRK
cases all beat faer. The result depends on workload and core type. On the
efficiency core, faer won the small QR and Cholesky cases. Four-thread dense
decompositions and repeated sparse solves also need work.

### Historical setup

- **Build** — LinearSpan numerical code through `e8eb11d`, timing harness
  `e8d412e`, Rust 1.100.0, Linux x86-64, release profile with thin LTO and
  one codegen unit. The benchmark crate enables Rayon. The public facade
  has no third-party dependencies with its default features.
- **Machine** — Intel Core Ultra 9 285H, AVX2 and FMA. The three full runs
  were restricted to logical CPUs 0–3. Five additional small-suite runs
  per core were pinned separately to CPU 2 and CPU 8. CPU numbering is
  machine-specific. Four requested threads do not establish that every
  kernel used four workers.
- **Inputs and samples** — See the deterministic [generators](../crates/linearspan-bench/src/data.rs)
  and [timing loops](../crates/linearspan-bench/src/bench.rs) for shapes,
  seeds and repetitions. Each process warms up before measuring. Per operation
  it runs one or two warm-up batches, then 3–9 timed batches. Times below
  are medians of process medians, including the named allocation policy.
- **Reading the tables** — Divide faer's median by LinearSpan's median
  **within each run**. The ratio column gives the median and range of those
  ratios. A win requires every unrounded ratio to exceed 1. The ranges are
  observed minima and maxima, without a statistical confidence claim.
  Peak memory and actual worker occupancy were not measured.
- **Scope** — These are Rust comparisons against faer. NumPy and SciPy
  provide independent numerical references. This run does not establish
  performance against NumPy, ndarray, nalgebra or each application kernel.

## Reproducing the current suite

Run from the repository root. On Linux, choose an appropriate affinity
mask for the host. The SciPy command requires a `python3` environment with
NumPy and SciPy. The ecosystem suite needs NumPy and the release binary.

```sh
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cargo build --release -p linearspan-bench
bin=target/release/linearspan-bench
"$bin" --oracles
"$bin" --scipy
mkdir -p target/measurements
for run in 1 2 3; do
    taskset -c 0-3 "$bin" --bench-tsv > "target/measurements/full-$run.tsv"
    taskset -c 0-3 python3 -B tools/benchmark_ecosystem.py --profile \
        > "target/measurements/eco-$run.tsv" 2> "target/measurements/eco-$run.jsonl"
    taskset -c 0-3 python3 -B tools/benchmark_ecosystem.py --scipy --profile \
        > "target/measurements/scipy-$run.tsv" 2> "target/measurements/scipy-$run.jsonl"
done
for cpu in 2 8; do
    for run in 1 2 3 4 5; do
        taskset -c "$cpu" "$bin" --bench-small-tsv > "target/measurements/small-$cpu-$run.tsv"
    done
done
python3 tools/compare_benchmarks.py --strict --runs 3 target/measurements/full-*.tsv
python3 tools/compare_benchmarks.py --strict --runs 3 target/measurements/eco-*.tsv
python3 tools/compare_benchmarks.py --strict --runs 3 target/measurements/scipy-*.tsv
python3 tools/compare_benchmarks.py --strict --runs 5 target/measurements/small-2-*.tsv
python3 tools/compare_benchmarks.py --strict --runs 5 target/measurements/small-8-*.tsv
```

The [comparison tool](../tools/compare_benchmarks.py) checks each run against
its suite catalog. In strict mode, every required
row must have a paired baseline and win in **every** run. Exit status 1
flags a miss or an unresolved comparison. Status 2 flags malformed or
incomplete input, including a missing workload or duplicate file. Each
observation is displayed without a ratio and has no vote. Omit `--strict`
for a diagnostic comparison of paired rows only.

Compare each core separately. A passing timing check covers only the
selected cases. Historical TSV files lack baseline versions and per-input
validation, so they cannot establish release readiness on their own.
To inspect archived samples from the historical suite, supply the earlier
manifest with `--manifest` after extracting it using
`git show 5a3716b:tools/benchmark_cases.tsv > target/measurements/old-cases.tsv`.
Use `--bench` or `--bench-small` for a human-readable single run.
`just bench-ecosystem --smoke` runs a quick integration check. The comparison
tool rejects smoke data and incomplete schedules.

## Historical numerical checks

All six [NIST StRD regression fixtures](../crates/linearspan-bench/src/nist.rs)
met their dataset-specific thresholds. Each entry is the lowest coefficient
log relative error in decimal digits, capped at 15. The two LinearSpan methods
use column equilibration. The faer column uses its unscaled column-pivoted QR.

| Dataset | Equilibrated QR | Thin SVD | faer CPQR |
| --- | ---: | ---: | ---: |
| Norris | 12.10 | 12.68 | 13.03 |
| Pontius | 12.36 | 11.68 | 12.43 |
| Longley | 11.57 | 11.29 | 10.91 |
| Wampler1 | 15.00 | 9.35 | 9.67 |
| Wampler2 | 13.20 | 12.56 | 13.14 |
| Filip | 8.19 | 7.35 | 8.30 |

Wampler1 has zero certified residual. Its QR coefficient score rose from
9.62 digits at `9b4d263` to the reporting cap after one guarded refinement
in `c1a1cc6`. The measured residual standard deviation was zero. Filip
remains difficult in the original polynomial basis. Centering improves the
residual diagnostic without establishing extra digits for those coefficients.

All 13 [faer differential checks](../crates/linearspan-bench/src/oracles.rs)
and 21 [NumPy 2.5.5 / SciPy 1.18.1 checks](../tools/scipy_oracles.py) passed.
The latter compare binary64 fixtures with independent dense and sparse
routines. Selected relative errors follow.

| Problem | Metric | Observed | Limit |
| --- | --- | ---: | ---: |
| 160 × 140 thin SVD | Reconstruction | 2.32e-15 | 1e-12 |
| 48 × 48 real Schur | Reconstruction | 4.16e-15 | 1e-12 |
| 120-row banded SPD | Solution | 3.20e-13 | 1e-11 |
| 100-row sparse Cholesky | Solution | 4.49e-15 | 1e-12 |
| 100-row Jacobi-PCG | True residual | 3.27e-13 | 1e-10 |

## Historical single-core sensitivity

Each cell gives the median faer / LinearSpan ratio and observed range over
five runs. Both operands and output use the layouts in the timing harness.
The full symmetric result includes the cost of mirroring the triangle.

| Operation | CPU 2, performance | CPU 8, efficiency |
| --- | ---: | ---: |
| Cholesky in-place 8x8 (reuse) | 3.826 (3.803–3.837) | 0.461 (0.461–0.464) |
| Cholesky factor 8x8 (owned) | 3.552 (3.479–3.636) | 0.526 (0.522–0.532) |
| Cholesky in-place 16x16 (reuse) | 2.916 (2.867–2.953) | 0.383 (0.378–0.421) |
| Cholesky factor 16x16 (owned) | 2.808 (2.790–2.825) | 0.441 (0.436–0.468) |
| Cholesky in-place 32x32 (reuse) | 2.178 (2.170–2.225) | 0.425 (0.420–0.437) |
| Cholesky factor 32x32 (owned) | 2.123 (2.092–2.149) | 0.442 (0.440–0.458) |
| SmallQr factor+solve 20x5 (reuse) | 2.028 (2.021–2.037) | 0.369 (0.360–0.373) |
| SmallQr factor+solve 20x5 (owned) | 2.299 (2.286–2.302) | 0.475 (0.464–0.483) |
| SmallQr factor+solve 32x16 (reuse) | 2.113 (2.079–2.120) | 0.722 (0.714–0.734) |
| SmallQr factor+solve 32x16 (owned) | 2.512 (2.510–2.523) | 0.894 (0.881–0.908) |
| GEMM 8x8 (reuse) | 1.168 (1.150–1.217) | 1.137 (1.114–1.156) |
| SYRK 8x8 (reuse, full sym) | 4.875 (4.816–4.930) | 1.917 (1.870–2.063) |
| GEMM 16x16 (reuse) | 1.195 (1.192–1.196) | 1.235 (1.234–1.236) |
| SYRK 16x16 (reuse, full sym) | 2.344 (2.337–2.377) | 1.495 (1.481–1.536) |
| GEMM 32x32 (reuse) | 1.137 (1.136–1.145) | 1.066 (1.062–1.075) |
| SYRK 32x32 (reuse, full sym) | 1.396 (1.253–1.626) | 1.210 (1.194–1.214) |

## Historical full suite

Each paired row uses the same requested thread count. Owned and warmed
buffers are separate. A direct sparse factorization and an iterative solve
have different work, as do pivoted and unpivoted QR. Their separate timings
are retained when no matching baseline exists. The older report at
`90f50c2` used different pairings and should be read as a historical snapshot.


### Small dense kernels

| Workload | Threads requested | LinearSpan | faer | Ratio (range) | Won every run |
| --- | ---: | ---: | ---: | ---: | --- |
| Cholesky in-place 8x8 (reuse) | 1 | 240.1 ns | 913.6 ns | 3.793 (3.690–3.805) | Yes |
| Cholesky factor 8x8 (owned) | 1 | 266.1 ns | 944.2 ns | 3.534 (3.490–3.574) | Yes |
| Cholesky in-place 16x16 (reuse) | 1 | 635.6 ns | 1.85 µs | 2.896 (2.811–2.931) | Yes |
| Cholesky factor 16x16 (owned) | 1 | 681.6 ns | 1.92 µs | 2.809 (2.794–2.813) | Yes |
| Cholesky in-place 32x32 (reuse) | 1 | 1.87 µs | 4.07 µs | 2.171 (2.169–2.185) | Yes |
| Cholesky factor 32x32 (owned) | 1 | 1.93 µs | 4.17 µs | 2.163 (2.132–2.168) | Yes |
| SmallQr factor+solve 20x5 (reuse) | 1 | 987.3 ns | 2.00 µs | 2.025 (2.024–2.030) | Yes |
| SmallQr factor+solve 20x5 (owned) | 1 | 905.3 ns | 2.07 µs | 2.283 (2.266–2.305) | Yes |
| SmallQr factor+solve 32x16 (reuse) | 1 | 5.10 µs | 10.82 µs | 2.111 (2.109–2.130) | Yes |
| SmallQr factor+solve 32x16 (owned) | 1 | 4.43 µs | 11.02 µs | 2.492 (2.486–2.518) | Yes |
| GEMM 8x8 (reuse) | 1 | 27.2 ns | 31.5 ns | 1.163 (1.151–1.167) | Yes |
| SYRK 8x8 (reuse, full sym) | 1 | 37.3 ns | 188.9 ns | 5.050 (5.049–5.194) | Yes |
| GEMM 16x16 (reuse) | 1 | 120.0 ns | 143.7 ns | 1.197 (1.196–3.520) | Yes |
| SYRK 16x16 (reuse, full sym) | 1 | 138.7 ns | 329.6 ns | 2.340 (2.299–2.406) | Yes |
| GEMM 32x32 (reuse) | 1 | 902.2 ns | 1.03 µs | 1.137 (1.137–1.137) | Yes |
| SYRK 32x32 (reuse, full sym) | 1 | 722.6 ns | 1.02 µs | 1.400 (1.398–1.407) | Yes |

### Tall designs and row-major products

| Workload | Threads requested | LinearSpan | faer | Ratio (range) | Won every run |
| --- | ---: | ---: | ---: | ---: | --- |
| gram_xtx 50kx20 | 1 | 1.13 ms | 649.30 µs | 0.577 (0.558–0.578) | No |
| gram_xtwx 50kx20 fused | 1 | 1.36 ms | 1.67 ms | 1.217 (1.185–1.233) | Yes |
| ColPivQr 50kx20 vs faer cpqr | 1 | 16.27 ms | 15.39 ms | 0.940 (0.926–0.948) | No |
| Unpivoted QR 50kx20 | 1 | — | 7.94 ms | — | Unpaired |
| SYRK 252x1000 row-major | 1 | 1.07 ms | 986.44 µs | 0.921 (0.911–0.927) | No |
| gram_xtx 50kx20 | 4 | 795.02 µs | 1.01 ms | 1.254 (1.205–1.297) | Yes |
| gram_xtwx 50kx20 fused | 4 | 1.29 ms | 2.02 ms | 1.559 (1.496–1.843) | Yes |
| ColPivQr 50kx20 vs faer cpqr | 4 | 16.25 ms | 16.96 ms | 1.043 (1.034–1.064) | Yes |
| Unpivoted QR 50kx20 | 4 | — | 13.73 ms | — | Unpaired |
| SYRK 252x1000 row-major | 4 | 592.67 µs | 300.39 µs | 0.500 (0.458–0.551) | No |

### Dense factorizations and products

| Workload | Threads requested | LinearSpan | faer | Ratio (range) | Won every run |
| --- | ---: | ---: | ---: | ---: | --- |
| GEMM N=128 | 1 | 64.08 µs | 56.57 µs | 0.883 (0.883–0.903) | No |
| Cholesky N=128 | 1 | 34.46 µs | 36.61 µs | 1.062 (1.012–1.071) | Yes |
| LU N=128 | 1 | 63.95 µs | 51.16 µs | 0.800 (0.788–0.805) | No |
| ColPivQr N=128 vs faer cpqr | 1 | 869.73 µs | 1.06 ms | 1.219 (1.203–1.225) | Yes |
| Unpivoted QR N=128 | 1 | — | 244.89 µs | — | Unpaired |
| SymEig N=128 | 1 | 2.19 ms | 1.12 ms | 0.513 (0.509–0.513) | No |
| ThinSvd N=128 | 1 | 3.97 ms | 1.65 ms | 0.416 (0.415–0.420) | No |
| GEMM N=256 | 1 | 480.33 µs | 451.92 µs | 0.941 (0.935–0.963) | No |
| Cholesky N=256 | 1 | 209.31 µs | 160.42 µs | 0.769 (0.762–0.774) | No |
| LU N=256 | 1 | 346.67 µs | 294.50 µs | 0.827 (0.824–0.892) | No |
| ColPivQr N=256 vs faer cpqr | 1 | 4.52 ms | 4.51 ms | 0.993 (0.988–1.001) | No |
| Unpivoted QR N=256 | 1 | — | 985.74 µs | — | Unpaired |
| SymEig N=256 | 1 | 8.08 ms | 4.69 ms | 0.581 (0.579–0.583) | No |
| ThinSvd N=256 | 1 | 15.74 ms | 8.17 ms | 0.519 (0.514–0.519) | No |
| GEMM N=512 | 1 | 3.89 ms | 3.84 ms | 0.986 (0.958–0.993) | No |
| Cholesky N=512 | 1 | 1.23 ms | 1.05 ms | 0.844 (0.827–0.859) | No |
| LU N=512 | 1 | 2.15 ms | 1.98 ms | 0.919 (0.916–0.944) | No |
| ColPivQr N=512 vs faer cpqr | 1 | 21.57 ms | 20.77 ms | 0.963 (0.956–0.965) | No |
| Unpivoted QR N=512 | 1 | — | 4.92 ms | — | Unpaired |
| SymEig N=512 | 1 | 37.53 ms | 22.80 ms | 0.617 (0.605–0.619) | No |
| ThinSvd N=512 | 1 | 88.73 ms | 45.24 ms | 0.510 (0.498–0.548) | No |
| GEMM N=1024 | 1 | 31.40 ms | 31.58 ms | 1.001 (0.993–1.006) | No |
| Cholesky N=1024 | 1 | 8.58 ms | 8.36 ms | 0.987 (0.974–0.992) | No |
| LU N=1024 | 1 | 14.63 ms | 13.85 ms | 0.959 (0.947–0.971) | No |
| ColPivQr N=1024 vs faer cpqr | 1 | 102.29 ms | 126.10 ms | 1.230 (1.229–1.247) | Yes |
| Unpivoted QR N=1024 | 1 | — | 29.34 ms | — | Unpaired |
| SymEig N=1024 | 1 | 222.85 ms | 135.36 ms | 0.610 (0.607–0.617) | No |
| ThinSvd N=1024 | 1 | 514.88 ms | 324.36 ms | 0.630 (0.628–0.654) | No |
| GEMM N=128 | 4 | 63.52 µs | 26.62 µs | 0.420 (0.392–0.459) | No |
| Cholesky N=128 | 4 | 34.88 µs | 59.96 µs | 1.742 (1.589–1.755) | Yes |
| LU N=128 | 4 | 67.93 µs | 98.15 µs | 1.434 (1.432–1.455) | Yes |
| ColPivQr N=128 vs faer cpqr | 4 | 868.71 µs | 1.18 ms | 1.360 (1.351–1.363) | Yes |
| Unpivoted QR N=128 | 4 | — | 814.75 µs | — | Unpaired |
| SymEig N=128 | 4 | 2.21 ms | 1.27 ms | 0.575 (0.543–0.598) | No |
| ThinSvd N=128 | 4 | 3.99 ms | 1.67 ms | 0.417 (0.408–0.471) | No |
| GEMM N=256 | 4 | 183.96 µs | 134.35 µs | 0.714 (0.580–0.759) | No |
| Cholesky N=256 | 4 | 207.75 µs | 198.74 µs | 0.957 (0.925–0.967) | No |
| LU N=256 | 4 | 349.05 µs | 393.13 µs | 1.126 (1.111–1.128) | Yes |
| ColPivQr N=256 vs faer cpqr | 4 | 4.53 ms | 4.59 ms | 1.016 (0.976–1.036) | No |
| Unpivoted QR N=256 | 4 | — | 2.22 ms | — | Unpaired |
| SymEig N=256 | 4 | 8.67 ms | 3.91 ms | 0.451 (0.436–0.480) | No |
| ThinSvd N=256 | 4 | 16.24 ms | 7.63 ms | 0.472 (0.462–0.479) | No |
| GEMM N=512 | 4 | 1.04 ms | 962.84 µs | 0.937 (0.737–0.938) | No |
| Cholesky N=512 | 4 | 1.22 ms | 672.49 µs | 0.551 (0.549–0.553) | No |
| LU N=512 | 4 | 2.24 ms | 1.55 ms | 0.685 (0.658–0.709) | No |
| ColPivQr N=512 vs faer cpqr | 4 | 22.27 ms | 12.43 ms | 0.558 (0.551–0.563) | No |
| Unpivoted QR N=512 | 4 | — | 6.86 ms | — | Unpaired |
| SymEig N=512 | 4 | 34.72 ms | 16.29 ms | 0.471 (0.458–0.517) | No |
| ThinSvd N=512 | 4 | 70.62 ms | 31.71 ms | 0.454 (0.442–0.456) | No |
| GEMM N=1024 | 4 | 8.07 ms | 8.06 ms | 0.992 (0.977–0.999) | No |
| Cholesky N=1024 | 4 | 9.72 ms | 3.32 ms | 0.356 (0.342–0.610) | No |
| LU N=1024 | 4 | 12.30 ms | 7.16 ms | 0.582 (0.564–0.667) | No |
| ColPivQr N=1024 vs faer cpqr | 4 | 98.43 ms | 46.50 ms | 0.472 (0.467–0.484) | No |
| Unpivoted QR N=1024 | 4 | — | 20.33 ms | — | Unpaired |
| SymEig N=1024 | 4 | 174.11 ms | 69.36 ms | 0.398 (0.391–0.490) | No |
| ThinSvd N=1024 | 4 | 448.09 ms | 152.05 ms | 0.335 (0.333–0.340) | No |

### Sparse and banded systems

| Workload | Threads requested | LinearSpan | faer | Ratio (range) | Won every run |
| --- | ---: | ---: | ---: | ---: | --- |
| HP n=100k b=2 BandedChol+solve | 1 | 3.05 ms | — | — | Unpaired |
| HP n=100k CSC SparseChol+solve | 1 | — | 12.84 ms | — | Unpaired |
| HP n=100k b=2 Takahashi trace(A^-1) | 1 | 1.51 ms | — | — | Unpaired |
| 2D Grid 50x50 AMD ordering only | 1 | 451.27 µs | — | — | Unpaired |
| 2D Grid 50x50 SparseChol+solve | 1 | 1.38 ms | 920.77 µs | 0.667 (0.652–0.677) | No |
| 2D Grid 50x50 SparseChol solve only | 1 | 86.69 µs | 26.56 µs | 0.306 (0.306–0.307) | No |
| 2D Grid 50x50 Jacobi-PCG (208 it) | 1 | 7.05 ms | — | — | Unpaired |
