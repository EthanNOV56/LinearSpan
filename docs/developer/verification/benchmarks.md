# LinearSpan performance and numerical accuracy

[Documentation](../../README.md) · [Reproduce the measurements](#reproducing-the-current-suite) · [0.1.0 criteria](../release-readiness.md)

## Measured on 2026-12-19

**Release pending.** At `b325b71`, LinearSpan won 111 of 115 main
comparisons and beat every scheduled rival on 55 of 77 ecosystem
workloads. These figures answer different questions. The main suite
includes 109 comparisons against faer and six against independent
references. The ecosystem report groups 271 pairs by workload, including
the thread count. The suites overlap and their totals cannot be added.

A win requires valid output on both sides and a strictly lower
LinearSpan median in every run. A single tie, loss or invalid result
blocks a win for the pair and its whole workload.

| Suite | Runs | Always faster | Tied or slower at least once | Failed validation |
| --- | ---: | ---: | ---: | ---: |
| Main Rust suite | 3 | 111 / 115 | 4 | 0 |
| Small, performance core | 5 | 20 / 20 | 0 | 0 |
| Small, efficiency core | 5 | 19 / 20 | 1 | 0 |
| faer, ndarray, nalgebra and NumPy | 3 | 183 / 206 | 22 | 1 |
| SciPy solvers | 3 | 28 / 30 | 2 | 0 |
| ndarray-linalg | 3 | 19 / 21 | 2 | 0 |
| Eigen and CHOLMOD | 3 | 13 / 14 | 1 | 0 |

- **Machine.** Intel Core Ultra 9 285H on Linux x86-64 with AVX2 and FMA.
  The main and ecosystem suites used CPUs 0–3. Small runs used CPU 2 and
  CPU 8 separately. Other cores could be active. These observations cover
  one machine. The ranges below show variation across runs.
- **Build.** Rust 1.100.0, release profile, thin LTO, one code generation
  unit, benchmark crate with Rayon. The main and small suites used the
  default benchmark features. All four ecosystem suites used a single
  Rust executable with the `ndarray-linalg` feature and system OpenBLAS
  0.3.32. External drivers used Python 3.14.0, NumPy 2.5.5 with
  scipy-openblas 0.3.34.237.2, SciPy 1.18.1 with scipy-openblas 0.3.31.dev,
  Eigen 3.4.0 and CHOLMOD 5.3.4.
- **Limitations.** The main suite has 11 additional one-sided observations.
  Thread counts are requested budgets. The tests exclude application
  integration. The full numerical check and the timing suites use
  different inputs.

### Where the main suite still falls short

Four GEMM comparisons against faer each lost one of three runs.
The misses were at orders 128, 256 and 512 on one thread and at
order 512 on four threads. The median paired ratio exceeded one
in all four cases. The small suite missed one run on the efficiency
core for the batch of 20 × 5 row-major QR problems (522.50 ns per
fit against 520.67 ns). The performance core won all five runs.

The table shows time per call, including **one fit** from a batch of
10,000 QR problems.
Each time is the median of process medians. Divide baseline time by
LinearSpan time within each run, then take the median and range of those
ratios. Rounding for display never determines the verdict.

| Workload | Threads | Baseline | LinearSpan | Baseline time | Ratio (range) | Always faster |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| QR, 10,000 distinct 20 × 5 matrices | 1 | faer | 390.34 ns | 2.04 µs | 5.170 (5.110–5.226) | Yes |
| Weighted Gram, 50,000 × 20 | 1 | faer | 653.75 µs | 1.791 ms | 2.681 (2.643–2.755) | Yes |
| Diagonal plus BᵀB/251, 252 × 1,000 | 1 | faer | 4.074 ms | 4.242 ms | 1.058 (1.041–1.081) | Yes |
| Weighted Gram, 50,000 × 20 | 4 | faer | 668.01 µs | 2.104 ms | 3.283 (2.920–3.579) | Yes |
| Diagonal plus BᵀB/251, 252 × 1,000 | 4 | faer | 1.147 ms | 1.386 ms | 1.212 (1.105–1.213) | Yes |
| GEMM, 128 | 1 | faer | 58.43 µs | 59.03 µs | 1.015 (0.999–1.030) | No |
| GEMM, 256 | 1 | faer | 519.36 µs | 508.55 µs | 1.003 (0.974–1.006) | No |
| GEMM, 512 | 1 | faer | 3.931 ms | 3.917 ms | 1.004 (0.996–1.008) | No |
| SymEig, 1,024 | 1 | faer | 109.839 ms | 139.904 ms | 1.276 (1.274–1.286) | Yes |
| Thin SVD, 1,024 | 1 | faer | 282.439 ms | 335.759 ms | 1.192 (1.189–1.203) | Yes |
| GEMM, 128 | 4 | faer | 20.48 µs | 25.77 µs | 1.246 (1.227–1.258) | Yes |
| GEMM, 256 | 4 | faer | 122.67 µs | 134.18 µs | 1.089 (1.086–1.098) | Yes |
| GEMM, 512 | 4 | faer | 974.40 µs | 983.60 µs | 1.011 (0.996–1.013) | No |
| SymEig, 1,024 | 4 | faer | 56.822 ms | 70.886 ms | 1.248 (1.247–1.260) | Yes |
| Thin SVD, 1,024 | 4 | faer | 127.574 ms | 162.240 ms | 1.250 (1.238–1.378) | Yes |
| Banded factor and solve, 100,000 | 1 | penta-ldl-proxy | 987.31 µs | 1.167 ms | 1.182 (1.162–1.184) | Yes |
| 50 × 50 grid, Jacobi-PCG | 1 | jacobi-pcg-proxy | 1.567 ms | 1.716 ms | 1.095 (1.082–1.113) | Yes |

### External comparisons

Across four suites, 243 of 271 pairs won all three runs. Of the 77
workloads, 51 of 73 with multiple baselines and all four with one
baseline passed [the combined comparison](#comparing-all-scheduled-rivals).
Another 21 workloads missed at least one timing and one failed
validation. Each driver counts separately, even when drivers share a
numerical backend.

| Baseline | Always faster | Tied or slower at least once | Failed validation |
| --- | ---: | ---: | ---: |
| faer | 62 / 71 | 9 | 0 |
| ndarray | 14 / 17 | 3 | 0 |
| nalgebra | 41 / 48 | 6 | 1 |
| NumPy | 66 / 70 | 4 | 0 |
| SciPy drivers | 28 / 30 | 2 | 0 |
| ndarray-linalg | 19 / 21 | 2 | 0 |
| Eigen | 12 / 13 | 1 | 0 |
| CHOLMOD | 1 / 1 | 0 | 0 |

The nalgebra thin SVD at order 1,024 failed the normalized error limit of
1e-12 in all three runs (seed `345195328`, measured 1.125e-10,
LinearSpan 2.751e-15). That comparison has no speed ratio. This result
applies to one input, version and driver configuration.

The NumPy timer includes the Python call and dispatch. On the reusable
8 × 8 matrix product, the median of process medians was 70 ns for
LinearSpan and 476 ns for NumPy. Larger matrices spend more time in the
numerical backend. These are the four comparisons that missed at least
one run against NumPy, plus the corresponding four-thread LU result.

| Workload | Threads | LinearSpan | NumPy | Runs won |
| --- | ---: | ---: | ---: | ---: |
| Dot product, 4,099 elements | 1 | 750 ns | 657 ns | 0 / 3 |
| LU and one solve, 128 | 1 | 53.17 µs | 55.22 µs | 1 / 3 |
| LU and one solve, 1,024 | 1 | 13.52 ms | 13.68 ms | 2 / 3 |
| LU and one solve, 1,024 | 4 | 4.94 ms | 5.17 ms | 3 / 3 |
| SymEig, 128 | 4 | 683.51 µs | 633.25 µs | 0 / 3 |

The LU comparison permutes the input rows to exercise pivot selection.
The main LU benchmark times factorization alone on a different matrix.
Each time column is summarized independently. The number of wins comes
from comparing times within each run.

LinearSpan won all four SciPy EVR comparisons and three of four EVD
comparisons. Thin SVD won all eight GESDD and GESVD comparisons. On the
50 × 50 grid the direct solve beat SuperLU, Eigen SimplicialLLT and
CHOLMOD in all three runs.

### Numerical checks

The run at `b325b71` passed 6 NIST datasets, 13 faer differential cases,
4 AMD patterns, 37 NumPy/SciPy comparisons and 19 analytic checks.
For the clustered 1,024-order SVD the relative reconstruction error was
3.24e-15. Absolute Frobenius orthogonality errors were 7.34e-14 and
7.42e-14 for the left and right bases.

| NIST design | Refined fit vs certificate, minimum digits | Refined fit vs exact solution of the binary64 design, minimum digits |
| --- | ---: | ---: |
| Norris | 14.06 | 16.02 |
| Pontius | 13.51 | 16.36 |
| Longley | 14.62 | 16.26 |
| Wampler1 | 15.00 | Exact |
| Wampler2 | 13.20 | 16.08 |
| Filip | 7.63 | 13.73 |

The certificate column caps reported digits at 15. The second column of
results uses rational arithmetic without a display cap. On Filip,
[centering before computing powers](../architecture/numerics.md#recovering-the-coefficients-of-the-original-polynomial)
and converting back gave 13.88 certificate digits. That fit uses a different
rounded design.

For the former 74-pair suite and its measurements, see
`git show 6d9c816:docs/benchmarks.md`.

## Weighted Gram memory

The [allocation test](../../../crates/linearspan-blas/tests/zero_alloc_blas.rs)
at `4bb15ec` uses the 50,000 × 20 column-major design and signed weights
from the timing suite. The logical payload of `X`, the weights and the
20 × 20 output totals 8,403,200 bytes. Storing a separate `WX` would add
at least 8,000,000 bytes.

| Kernel | Requested threads | Extra heap upper bound (bytes) | Workspace capacity (bytes) |
| --- | ---: | ---: | ---: |
| AVX2 + FMA | 1 | 25,600 | 25,600 |
| AVX2 + FMA | 4 | 25,600 | 25,600 |
| Scalar | 1 | 20,480 | 20,480 |
| Scalar | 4 | 81,920 | 81,920 |

The test starts with an empty workspace inside a warmed execution context.
The cumulative bytes requested from the allocator during the first call
bound the peak temporary heap. The next three calls allocate, resize and
free zero buffers. This excludes thread startup, stacks and allocator
overhead. It does not measure process RSS or faer's peak memory.

```sh
export RAYON_NUM_THREADS=4
cargo test --release -p linearspan-blas --features rayon --test zero_alloc_blas -- --nocapture
cargo test --release -p linearspan-blas --no-default-features --features rayon --test zero_alloc_blas -- --nocapture
```

## Current comparison protocol

The [case list](../../../tools/benchmark_cases.tsv) has 115 required pairs and 11
one-sided observations in the full suite. The small suite has 20 pairs.
Each pair uses the same input and iteration count on both sides.
[Sample order](../../../crates/linearspan-bench/src/timing.rs) alternates between
LinearSpan first and baseline first, including warm-up rounds. The TSV
records the baseline and version, validation status, warm-up count,
calls per batch and chronological integer nanoseconds for whole timed
batches. The comparison tool recomputes per-call minima and medians and
rejects mismatched versions or sample plans.

- [QR](../../../crates/linearspan-bench/src/qr_cases.rs) uses four designs.
  The unmodified input compares adaptive factorization with faer CPQR.
  A zero first column triggers pivoting at the initial screen. A nonzero
  duplicate of the first column at the end also forces pivoting, after
  attempting an ordered factorization. Both comparisons include the work
  before pivoting and check the dependent solve. The ordered comparison
  uses a perturbed diagonal with singular values in [0.5, 4.5]. It checks
  that the input order survives and compares with faer unpivoted QR.
  Each design checks the permutation, rank and Gram identity. The separate
  unpivoted timing on the unmodified design is a diagnostic.
- [Grid](../../../crates/linearspan-bench/src/grid_reference.rs) ordering includes
  symbolic fill on both sides. Independent elimination-tree walks check the
  strict lower count for each permutation. The Jacobi-PCG proxy rebuilds
  the preconditioner and checks symmetry. Both solves start at zero, allow
  2,000 steps and must meet a recomputed relative residual of 1e-10.
- [HP filtering](../../../crates/linearspan-bench/src/hp_reference.rs) uses a
  pentadiagonal LDLᵀ reference for factor-and-solve, repeated solve and
  two selected-inverse traces. The general CSC solve is an observation.
  The HP and PCG proxies are independent local algorithms for ordinary
  scales.

- [Small QR](../../../crates/linearspan-bench/src/batch_qr.rs) includes 10,000
  distinct row-major 20 × 5 problems. Both implementations retain the
  coefficients. Validation includes the least-squares stationarity residual.
- [Row-major SYRK](../../../crates/linearspan-bench/src/bench.rs) forms both
  `B Bᵀ` and `diag(d) + BᵀB / 251` on a 252 × 1,000 matrix. The outputs
  have orders 252 and 1,000 respectively. Both include symmetric writeback.

[Output checks](../../../crates/linearspan-bench/src/timing_checks.rs) run outside
the timers. Passing a validation check on one fixture says nothing about
timing on other inputs. The [release criteria](../release-readiness.md)
also require numerical validation and allocation measurements.

## Ecosystem comparisons

The [separate catalog](../../../tools/ecosystem_plan.py) defines 206 required pairs,
including 41 from [upstream properties](upstream-regressions.md#timed-counterparts).
The unpublished `linearspan-bench` crate pins faer 0.23.2, nalgebra 0.34.2
and ndarray 0.17.2. Its Python driver reports NumPy and the linked BLAS
version. No published crate links any of them. The tests derived from
[upstream properties](upstream-regressions.md) run with the Rust
facade on its own.

| Contract | Included baselines |
| --- | --- |
| Dot, GEMV, GEMM, Gram, weighted Gram and SYRK with a diagonal update | faer, ndarray, nalgebra and NumPy |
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

The [driver](../../../tools/benchmark_ecosystem.py) generates each binary64
fixture once from a fixed PCG64 seed. Rust workers receive its physical
bytes. On one thread the pair alternates after each timed batch. NumPy
and SciPy run directly in the Python coordinator for that group.
For four requested threads, each side runs in a separate process that
exits before the next one starts. Python workers regenerate the input
and verify its SHA-256 digest. The order is A, B, B, A. Each block warms
once, avoiding a competing thread pool that spins after a BLAS call.
Each worker gives its thread budget to the runtime it uses. LinearSpan
and faer use Rayon with BLAS limited to one thread. NumPy, SciPy and
ndarray-linalg get the requested BLAS budget with Rayon limited to one.
This matters when the optional OpenBLAS library starts worker threads as
soon as the executable loads. Startup, data transfer and result extraction
stay outside all timers.
`--profile` additionally samples Linux scheduler time outside the timed
runs. CPU time includes spinning and cannot establish useful scaling.

On Linux, `--single-cpu 2` pins both workers and their coordinator to
CPU 2 for one-thread comparisons. Choose a CPU in the current affinity
mask. The four-thread comparisons keep the full mask. Without this option
all groups inherit the launcher's mask. Check `cpus` in each group's JSON
log and compare runs with matching affinity settings.

The [untimed checks](../../../tools/ecosystem_validation.py) require finite
results and normalized errors at most 1e-12 for dense comparisons. They check symmetry bit for
bit and recompute selected dot products with `math.fsum`. Eigensystems
and thin SVD must have the requested shapes and pass relative Frobenius
reconstruction and orthogonality checks. A basis missing the nullspace can
reconstruct an input exactly while still violating the API.
If a returned result fails validation, the driver preserves both sample
series, identifies the failing side and finishes with status 3. The pair
receives no speed ratio. A worker crash can stop the run earlier and
leave an incomplete table. Neither outcome counts as a win.

## SciPy solver comparisons

`just bench-ecosystem --scipy` runs 30 separate pairs. The ordinary ecosystem
suite requires only NumPy. The specialist suite imports SciPy in the Python
workers and records its version, BLAS, LAPACK and NumPy in the TSV. The
[adapters](../../../tools/scipy_benchmark.py) keep driver IDs separate. Two calls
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

## Optional native comparisons

The following suites reuse the [same fixtures and sample counts](../../../tools/ecosystem_plan.py).
They have separate reports and do not change the 0.1.0 workload list.
Both compare Cholesky, LU with a solve, symmetric eigenpairs and thin SVD at
orders 128 and 512, plus a 50,000 × 20 least-squares fit. Single-thread
runs also cover two rectangular rank-one SVDs and a spectral cutoff.
Validation uses [independent checks](../../../tools/ecosystem_validation.py)
outside the timer. All inputs use the same column-major binary64 payload.

| Command | Requirements in addition to NumPy | Pairs |
| --- | --- | ---: |
| `just bench-ndarray-linalg` | System OpenBLAS development files and `pkg-config` | 12 single-thread and 9 four-thread |
| `just bench-eigen` | A C++20 GCC or Clang toolchain, Eigen, SuiteSparse CHOLMOD 5 and their `pkg-config` files | 13 Eigen and 1 CHOLMOD, all single-thread |

The [ndarray-linalg adapter](../../../crates/linearspan-bench/src/ecosystem/ndarray_linalg_adapter.rs)
uses the [Rust LAPACK interface](https://docs.rs/ndarray-linalg/0.18.1/ndarray_linalg/)
with `openblas-system`. The feature is off by default. Its own default
features stay off so [ordinary ndarray](../../../crates/linearspan-bench/src/ecosystem/ndarray_adapter.rs)
continues to use matrixmultiply. The TSV records the crate version and
the system OpenBLAS version reported by `pkg-config`. Record any runtime
library overrides separately. Several LAPACK interfaces can share a backend.

The [C++ worker](../../../crates/linearspan-bench/eigen.cpp) runs in a
separate process on little-endian hosts. The recipe uses `-O3 -march=native`
without fast math. [Eigen](https://libeigen.gitlab.io/eigen/docs-nightly/group__TutorialLinearAlgebra.html)
uses LLT, partial-pivot LU, column-pivoted QR, SelfAdjointEigenSolver
and BDCSVD. The 50 × 50 shifted grid compares Eigen SimplicialLLT and
[SuiteSparse CHOLMOD](https://github.com/DrTimothyAldenDavis/SuiteSparse)
with AMD ordering. The timer includes symbolic analysis, factorization
and the solve. The separate grid stencil checks the residual.

Run each recipe with `--smoke` to verify the setup. For repeated measurements
build once, then use `python3 -B tools/benchmark_ecosystem.py` with
`--ndarray-linalg` or `--eigen` and `--profile` for each run. Finish a
suite before rebuilding the Rust binary with a different feature set.
The same strict comparator accepts each suite separately.

## Comparing all scheduled rivals

The four ecosystem suites share 77 workloads defined by operation,
shape, layout, fixture, ownership and requested threads. They contain
271 pairs. Of the 77 workloads, 73 have multiple baselines and four have
only a SciPy reference. The largest field has seven drivers from six
libraries. For example, the single-thread symmetric eigenproblem at order
512 includes faer, nalgebra, NumPy, SciPy EVR and EVD, ndarray-linalg
and Eigen. A win against one driver does not imply a win against another.

Build the C++ worker first, then keep the same LAPACK-enabled Rust
executable for all four suites. Use a fresh directory for each series.
The example uses Bash and Linux CPU affinity.

```bash
just bench-eigen --smoke
cargo build --release -p linearspan-bench --features ndarray-linalg
out=$(mktemp -d target/rivals.XXXXXX)
for suite in ecosystem scipy ndarray-linalg eigen; do
    flags=()
    if [[ $suite != ecosystem ]]; then flags+=("--$suite"); fi
    for run in 1 2 3; do
        stem="$out/$suite-$run"
        rc=0
        taskset -c 0-3 python3 -B tools/benchmark_ecosystem.py --profile "${flags[@]}" \
            > "$stem.tsv" 2> "$stem.jsonl" || rc=$?
        if (( rc != 0 && rc != 3 )); then exit "$rc"; fi
    done
done
python3 -B tools/compare_benchmarks.py --all-rivals --runs 3 "$out"/*.tsv
```

The comparator checks the Rust executable and input SHA-256 digests,
complete schedules, sample counts and baseline versions. It requires
the same number of runs for each suite. For each driver, compare the
two medians from the same paired run. A tie or loss in any run prevents
a workload win. A numerical failure on either side marks the workload
invalid, including when other drivers passed. Keep the JSON logs and
record the CPU mask, C++ build and linked libraries separately. The
digests cannot establish those conditions or independent execution.
Older TSV files without digests support only single-suite comparisons.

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

The [comparison tool](../../../tools/compare_benchmarks.py) checks each run against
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
