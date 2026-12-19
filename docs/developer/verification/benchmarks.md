# LinearSpan performance and numerical accuracy

[Documentation](../../README.md) · [Reproduce the measurements](#reproducing-the-current-suite) · [0.1.0 criteria](../release-readiness.md)

## Measurements on 2026-12-19

**Release pending.** At `0eb1776`, LinearSpan won 115 of 115 main
comparisons and beat every scheduled rival on 63 of 77 ecosystem
workloads. The main suite includes 109 comparisons against faer and six
against independent references. The ecosystem report groups 271 pairs
by workload, including the thread count. The suites overlap and their
totals cannot be added.

LinearSpan wins a pair when both outputs validate and its median time
is strictly lower in every run. It wins a workload when it wins every
scheduled pair for that input and thread count.

| Suite | Runs | Always faster | Tied or slower at least once | Failed validation |
| --- | ---: | ---: | ---: | ---: |
| Main Rust suite | 3 | 115 / 115 | 0 | 0 |
| Small, performance core | 5 | 20 / 20 | 0 | 0 |
| Small, efficiency core | 5 | 20 / 20 | 0 | 0 |
| faer, ndarray, nalgebra and NumPy | 3 | 190 / 206 | 15 | 1 |
| SciPy solvers | 3 | 29 / 30 | 1 | 0 |
| ndarray-linalg | 3 | 20 / 21 | 1 | 0 |
| Eigen and CHOLMOD | 3 | 14 / 14 | 0 | 0 |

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

### Main suite and small problems

LinearSpan won all 115 required comparisons in three independent
processes. The closest result was GEMM at order 512. The smallest
throughput advantages over faer were 0.66% on four threads and 1.10%
on one. Those margins are small enough to warrant a repeat before
release. All 20 small cases passed in five processes on each core type.

Each time is the median of process medians, in time per call. The first
row reports **one fit** from a batch of 10,000 QR problems. For each run
we divide baseline time by LinearSpan time, then report the median and
range of those ratios. We use unrounded values to decide each comparison.

| Workload | Threads | Baseline | LinearSpan | Baseline time | Ratio (range) | Always faster |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| QR, 10,000 distinct 20 × 5 matrices | 1 | faer | 333.57 ns | 2.03 µs | 6.095 (5.919–6.140) | Yes |
| Weighted Gram, 50,000 × 20 | 1 | faer | 667.51 µs | 1.715 ms | 2.565 (2.547–2.607) | Yes |
| Diagonal plus BᵀB/251, 252 × 1,000 | 1 | faer | 3.974 ms | 4.103 ms | 1.036 (1.032–1.036) | Yes |
| Weighted Gram, 50,000 × 20 | 4 | faer | 688.49 µs | 2.098 ms | 3.047 (2.837–3.643) | Yes |
| Diagonal plus BᵀB/251, 252 × 1,000 | 4 | faer | 1.141 ms | 1.325 ms | 1.161 (1.157–1.220) | Yes |
| GEMM, 128 | 1 | faer | 53.86 µs | 56.32 µs | 1.043 (1.039–1.046) | Yes |
| GEMM, 256 | 1 | faer | 433.84 µs | 452.11 µs | 1.046 (1.038–1.062) | Yes |
| GEMM, 512 | 1 | faer | 3.618 ms | 3.696 ms | 1.015 (1.011–1.024) | Yes |
| Cholesky, 512 | 1 | faer | 842.19 µs | 1.053 ms | 1.251 (1.245–1.263) | Yes |
| SymEig, 512 | 1 | faer | 14.961 ms | 22.457 ms | 1.496 (1.483–1.501) | Yes |
| GEMM, 1,024 | 1 | faer | 29.229 ms | 30.506 ms | 1.039 (1.037–1.051) | Yes |
| LU, 1,024 | 1 | faer | 12.178 ms | 13.638 ms | 1.111 (1.078–1.121) | Yes |
| SymEig, 1,024 | 1 | faer | 101.421 ms | 131.721 ms | 1.297 (1.295–1.302) | Yes |
| Thin SVD, 1,024 | 1 | faer | 266.579 ms | 321.056 ms | 1.208 (1.198–1.210) | Yes |
| GEMM, 128 | 4 | faer | 19.69 µs | 24.76 µs | 1.255 (1.230–1.258) | Yes |
| GEMM, 256 | 4 | faer | 122.62 µs | 134.70 µs | 1.098 (1.092–1.132) | Yes |
| GEMM, 512 | 4 | faer | 950.45 µs | 974.69 µs | 1.014 (1.007–1.026) | Yes |
| Cholesky, 512 | 4 | faer | 375.39 µs | 692.73 µs | 1.853 (1.780–1.867) | Yes |
| SymEig, 512 | 4 | faer | 8.373 ms | 16.812 ms | 1.919 (1.396–2.026) | Yes |
| GEMM, 1,024 | 4 | faer | 7.734 ms | 8.057 ms | 1.039 (1.033–1.047) | Yes |
| LU, 1,024 | 4 | faer | 4.241 ms | 7.359 ms | 1.756 (1.735–2.475) | Yes |
| SymEig, 1,024 | 4 | faer | 47.740 ms | 70.666 ms | 1.480 (1.435–1.546) | Yes |
| Thin SVD, 1,024 | 4 | faer | 119.324 ms | 159.638 ms | 1.341 (1.299–1.355) | Yes |
| Banded factor and solve, 100,000 | 1 | penta-ldl-proxy | 981.69 µs | 1.164 ms | 1.186 (1.181–1.187) | Yes |
| 50 × 50 grid, Jacobi-PCG | 1 | jacobi-pcg-proxy | 1.561 ms | 1.711 ms | 1.104 (1.096–1.104) | Yes |

### External comparisons

Across four suites, 253 of 271 pairs won all three runs. Of the 77
workloads, 59 of the 73 with multiple baselines and all four with one
baseline passed [the combined comparison](#comparing-all-scheduled-rivals).
Thirteen workloads missed at least one timing and one lacked a valid
baseline. Each driver counts separately, even when drivers share a
numerical backend.

| Baseline | Always faster | Tied or slower at least once | Failed validation |
| --- | ---: | ---: | ---: |
| faer | 64 / 71 | 7 | 0 |
| ndarray | 15 / 17 | 2 | 0 |
| nalgebra | 44 / 48 | 3 | 1 |
| NumPy | 67 / 70 | 3 | 0 |
| SciPy drivers | 29 / 30 | 1 | 0 |
| ndarray-linalg | 20 / 21 | 1 | 0 |
| Eigen | 13 / 13 | 0 | 0 |
| CHOLMOD | 1 / 1 | 0 | 0 |

Nine pairs lost all three runs. These were the 4,099-element dot
product against all four vector libraries, the 17-element norm against
ndarray and nalgebra, and GEMM at orders 8 and 128 and LU with a solve
at order 32 against faer. All nine were on one thread. Of the eight
other timing misses, five won once and three won twice. For example,
one-thread GEMM at order 256 missed faer by 11 ns in the second run
and 4.06 µs in the third. Both count as misses.

The nalgebra thin SVD at order 1,024 failed the normalized error limit of
1e-12 in all three runs (seed `345195328`, measured 1.125e-10,
LinearSpan 2.751e-15). That comparison has no speed ratio. This result
applies to one input, version and driver configuration.

The NumPy timer includes Python calls, NumPy dispatch and result
handling. An empty Python function in the same loop took 9.82–9.91 ns
per call on one thread. This measures loop and call overhead only.
No costs are subtracted. Both GEMM implementations reuse output storage.

Against NumPy, LinearSpan won 43 of 46 one-thread comparisons and
all 24 four-thread comparisons in every run. The table includes every
miss and selected wins. Each time is the median of three process medians.
The two time columns are summarized independently. Wins count paired
runs, so the faster column need not win two out of three times.

| Workload | Threads | LinearSpan | NumPy | Runs won |
| --- | ---: | ---: | ---: | ---: |
| Dot, 4,099 elements | 1 | 756.28 ns | 607.56 ns | 0 / 3 |
| Dot, 1,000,000 elements | 1 | 349.97 µs | 347.01 µs | 2 / 3 |
| GEMM, 8 | 1 | 46.91 ns | 472.14 ns | 3 / 3 |
| GEMM, 1,024 | 1 | 29.144 ms | 30.493 ms | 3 / 3 |
| LU and one solve, 256 | 1 | 323.42 µs | 305.39 µs | 1 / 3 |
| LU and one solve, 1,024 | 1 | 12.695 ms | 13.304 ms | 3 / 3 |
| GEMM, 1,024 | 4 | 7.664 ms | 7.810 ms | 3 / 3 |
| LU and one solve, 1,024 | 4 | 4.354 ms | 5.015 ms | 3 / 3 |

The LU comparison permutes the input rows to exercise pivot selection.
The main suite times factorization alone on a different matrix.

One outlying NumPy block illustrates the limits of a timing ratio.
For four-thread GEMM at order 512, the first three NumPy samples took
6.00, 10.00 and 10.00 ms in run one. The second block took 1.01–1.02 ms.
Keeping all six samples gave a 3.62× ratio in that run. The next two
runs gave 1.04× and 1.01×. A separate CPU-time measurement cannot
explain delays in an earlier timed block.

LinearSpan won all four SciPy EVR comparisons and three of four EVD
comparisons. For four-thread EVD at order 512, LinearSpan took 8.36,
11.56 and 8.26 ms, against 9.62, 9.66 and 9.80 ms. Thin SVD won all
eight comparisons against GESDD and GESVD. The cutoff eigensystem at
order 32 missed ndarray-linalg once, taking 2.51 µs against 2.19 µs.
On the 50 × 50 grid the direct solve beat SuperLU, Eigen SimplicialLLT
and CHOLMOD in all three runs.

### Single-core diagnostic

A separate three-run repeat used the same executables, seeds and input
hashes. For one-thread comparisons we pinned workers and coordinator
to CPU 2 (`--single-cpu 2`). The four-thread mask stayed at CPUs 0–3.
The repeat passed 258 of 271 pairs and 69 of 77 workloads. The same
nalgebra SVD failed validation. These results do not replace the runs
above.

For each implementation in the 201 valid one-thread pairs, divide
the median absolute deviation of its three process medians by their
median. The median of these 402 relative deviations fell from 0.80% to
0.28%. Seven pairs changed from a miss to a win and two went the other
way. One-thread wins rose from 186 to 191. Four-thread wins stayed at
67 of 69, though the missed GEMM size against faer changed from 256 to
512. The four-thread EVD at order 512 missed SciPy in both suites.

### What the Python call costs

A separate diagnostic on CPU 2 used the same 4,099-element fixture and
the OpenBLAS `ddot` entry point loaded by NumPy. A native loop called
`ddot` on the same two arrays as the Python calls. All input buffers were
64-byte aligned. We measured four paths in shuffled order and immediately
repeated each group in reverse. After four warm-up groups, each process
recorded 31 such pairs of groups with 256 calls per batch.

Across seven processes, median times were 751 ns for LinearSpan, 599 ns
for `np.dot(x, y)`, 520 ns for `x.dot(y)` and 324 ns for direct `ddot`.
The median paired difference between `np.dot` and `ddot` was 276 ns.
It includes Python dispatch, result handling and differences between the
timing loops. The three NumPy paths returned identical bits. At 1,024
elements, LinearSpan took 147 ns and `np.dot` took 296 ns. These figures
describe one machine and one build. Only the public calls count in the
comparison table.

### Numerical checks

The run at `0eb1776` passed 6 NIST datasets, 13 faer differential cases,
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
at `0eb1776` uses the 50,000 × 20 column-major design and signed weights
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
Before either suite starts, LinearSpan and faer each run 20 untimed
128 × 128 matrix multiplications, alternating which library goes first.
The earlier measurements above used 40 untimed calls to LinearSpan alone.
Each pair uses the same input and iteration count on both sides.
[Sample order](../../../crates/linearspan-bench/src/timing.rs) alternates between
LinearSpan first and baseline first, including warm-up rounds. Each
timed pair uses at least one warm-up and an even number of measured
rounds. If the previous round ended with B, the next begins with B.
With odd counts one side gets an extra consecutive batch, which can
change the median for cache-sensitive operations. Strict comparisons
reject unbalanced sampled pairs.

Use `cargo build --release -p linearspan-bench` for timings. The CLI
rejects timing modes and the ecosystem worker when Rust debug assertions
are enabled. This catches accidental development builds, including renamed
executables. Record the build command and binary digest too. A custom
profile can disable assertions without enabling optimization.

The TSV records the baseline and version, validation status, warm-up
count, calls per batch and the elapsed time of each batch in integer
nanoseconds, in measurement order. The comparison tool recomputes
per-call minima and medians and rejects mismatched versions or sample
plans. Required pairs that fail validation stay in the denominator
and have no speed ratio.

An order check on CPU 2 varied the first implementation while keeping
the million-element vectors and four calls per batch fixed. There
were two warm-ups and 14 comparisons per order across seven processes.
With nine timed rounds, LinearSpan beat NumPy 14 times if it started and
zero times if NumPy started. With ten rounds the counts were five and
four. With twelve they were four and four. The nine-round tests are
diagnostics only.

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
bytes. All workers place each nonempty dot and norm input at a 64-byte
boundary before timing. This controls for loads that cross cache lines.
Results for those vectors describe aligned, contiguous inputs.
On one thread, each side goes first in exactly half of the timed rounds.
NumPy and SciPy run directly in the Python coordinator for that group.
For four requested threads, each side runs in a separate process that
exits before the next one starts. Python workers regenerate the input
and verify its SHA-256 digest. Four equal blocks run in the order
LinearSpan, baseline, baseline, LinearSpan. Each block starts a fresh
process and warms up once. This keeps an idle thread pool from spinning
on the other implementation's time.
Each worker gives its thread budget to the runtime it uses. LinearSpan
and faer use Rayon with BLAS limited to one thread. NumPy, SciPy and
ndarray-linalg get the requested BLAS budget with Rayon limited to one.
This matters when the optional OpenBLAS library starts worker threads as
soon as the executable loads. Startup, data transfer and result extraction
stay outside all timers.

With `--profile`, the JSON log separates two observations.

- `blocks` records each four-thread process's warm-up time and sample
  count. On Linux the coordinator reads the worker's thread counters
  before warm-up and after the last timed call. When available, the log
  gives the observed CPU masks, aggregate CPU time and involuntary
  context switches over that interval. This includes warm-up and
  communication. A short-lived thread can escape both snapshots.
- `scheduler` describes a separate set of calls after validation,
  once per side. It cannot explain a delay in an earlier timed call.

CPU time includes spinning. Neither observation measures useful work
or changes the timing decision. Keep every sample from both sides.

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

## Native benchmark suites

The following suites reuse the [same fixtures and sample counts](../../../tools/ecosystem_plan.py).
Both are part of the [0.1.0 comparison](../release-readiness.md#performance-decision).
Their native dependencies are only needed to run these benchmarks.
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
complete schedules, sample counts and baseline versions. The Eigen suite
also records the SHA-256 digest of its C++ worker in `cpp_binary_sha256`.
A combined comparison requires the same C++ build for every Eigen and
CHOLMOD row and the same number of runs for each suite. For each driver, compare the
two medians from the same paired run. A tie or loss in any run prevents
a workload win. A numerical failure on either side marks the workload
invalid, including when other drivers passed. Keep the JSON logs and
record the CPU mask, C++ build and linked libraries separately. The
digests cannot establish those conditions or independent execution.
Older TSV files without the required digests support only single-suite
comparisons. Keep Eigen tables with and without the C++ digest separate.
To inspect ecosystem samples from an earlier schedule, use that
revision's `compare_benchmarks.py` and `ecosystem_plan.py` together.

## Checking the 0.1.0 timing limit

Keep the win report. Run a separate check against the
[release criteria](../release-readiness.md#performance-decision) with
the same files. The ecosystem command uses `out` from the preceding
example. The other commands use the files generated below.

```bash
python3 -B tools/compare_benchmarks.py --release-0-1 --all-rivals "$out"/*.tsv
python3 -B tools/compare_benchmarks.py --release-0-1 target/measurements/full-*.tsv
python3 -B tools/compare_benchmarks.py --release-0-1 target/measurements/small-2-*.tsv
python3 -B tools/compare_benchmarks.py --release-0-1 target/measurements/small-8-*.tsv
```

The release report uses **LinearSpan time divided by baseline time**.
This is the reciprocal of the speed ratio in the win report. For each
pair it takes the largest ratio of process medians. Both sides use the
same number of iterations, so the check compares integer nanosecond
totals and preserves the midpoint of even samples exactly.

| Status | Interpretation |
| --- | --- |
| `WIN` | LinearSpan was faster in every run. |
| `WITHIN` | At least one tie or loss, with every ratio at or below 1.5. |
| `OVER` | At least one ratio exceeded 1.5. |
| `INVALID` | Validation failed. No timing ratio is reported. |
| `OBSERVATION` | Only one side was measured. No timing decision. |

An `OVER` or `INVALID` result in the `required` scope fails the check.
For the 173 `follow-up` pairs the tool still blocks any LinearSpan
validation failure. It reports baseline errors separately. Supply all
three main and ecosystem runs and five small runs per core type.
Incomplete datasets, smoke runs and missing raw samples are rejected.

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
