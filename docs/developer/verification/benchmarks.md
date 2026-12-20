# LinearSpan performance and numerical accuracy

[Documentation](../../README.md) · [Reproduce the measurements](#reproducing-the-current-suite) · [0.1.0 criteria](../release-readiness.md)

## 0.1.0 measurements on 2026-12-19

At [`3b5149c`](https://github.com/EthanNOV56/LinearSpan/commit/3b5149ca005fb43bccb20feb5eafd5ab0ab4e1a4),
LinearSpan won 115 of 115 main comparisons and beat every scheduled
rival on 70 of 77 ecosystem workloads. A workload includes its thread
count. The two suites overlap. These are the results of the complete
[recheck](#first-run-and-recheck) after one pair missed the initial gate.

All 98 ecosystem pairs in the [0.1.0 timing check](#checking-the-010-timing-limit)
met the limit of 1.5 times the baseline median in every run. LinearSpan
won 91 of those pairs outright. The [roadmap](../roadmap.md#after-010)
identifies every remaining timing miss and invalid comparison across
all 271 pairs.

The [0.1.0 release](https://github.com/EthanNOV56/LinearSpan/releases/tag/v0.1.0)
publishes summary results. The original samples, diagnostic logs and
benchmark lockfile remain local. To collect your own samples, run the
[main and small suites](#reproducing-the-current-suite) and the
[ecosystem suites](#comparing-all-scheduled-rivals), then
[check the timing limit](#checking-the-010-timing-limit).
Fresh runs can resolve different transitive dependencies and give
different timings.

LinearSpan wins a pair when both outputs validate and its median time
is strictly lower in every run. It wins a workload when it wins every
scheduled pair for that input and thread count.

| Suite | Runs | Always faster | Tied or slower at least once | Failed validation |
| --- | ---: | ---: | ---: | ---: |
| Main Rust suite | 3 | 115 / 115 | 0 | 0 |
| Small, performance core | 5 | 20 / 20 | 0 | 0 |
| Small, efficiency core | 5 | 20 / 20 | 0 | 0 |
| faer, ndarray, nalgebra and NumPy | 3 | 198 / 206 | 7 | 1 |
| SciPy solvers | 3 | 30 / 30 | 0 | 0 |
| ndarray-linalg | 3 | 21 / 21 | 0 | 0 |
| Eigen and CHOLMOD | 3 | 14 / 14 | 0 | 0 |

- **Machine.** Intel Core Ultra 9 285H on Linux x86-64 with AVX2 and FMA.
  The main suite used CPUs 0–3. Small runs used CPU 2 and CPU 8 separately.
  In all four ecosystem suites both sides used CPU 2 for one thread
  and CPUs 0–3 for four threads. A [separate repeat](#scheduling-diagnostic)
  allowed one-thread runs to move within CPUs 0–3. Other cores could be
  active. The measurements cover one machine.
- **Build.** Rust 1.100.0, `cargo build --release --locked`, optimization
  level 3, thin LTO, one code generation unit, debug assertions off.
  Both Rust executables used LLD 21.1.8 (`-C link-arg=-fuse-ld=lld`)
  without a native CPU target. The C++ worker used GCC 15.2.0 with
  `-O3 -DNDEBUG -march=native`. The benchmark crate enables Rayon.
  The main and small suites used the default benchmark features.
  All four ecosystem suites used a single
  Rust executable with the `ndarray-linalg` feature and system OpenBLAS
  0.3.32. External drivers used Python 3.14.0, NumPy 2.5.5 with
  scipy-openblas 0.3.34.237.2, SciPy 1.18.1 with scipy-openblas 0.3.31.dev,
  Eigen 3.4.0 and CHOLMOD 5.3.4.
- **Limitations.** The main suite has 11 additional one-sided observations.
  Thread counts are requested budgets. The tests exclude application
  integration. The full numerical check and the timing suites use
  different inputs.

| Executable | SHA-256 for these runs |
| --- | --- |
| Main and small | `8ddc377cec2673b488320514688ea6a3a6e7649cba287305f7a90489dff4f0ad` |
| All four ecosystem suites | `34f34e161f82615e8d75a02ca95aff594ad720b352e5ba6bda4c95cc7fdd68b6` |
| Eigen and CHOLMOD worker | `56f2e360169c8ecc9c9d52c13927e9b6c5c53db6531efc5d6a16f056466a8865` |

### Main suite and small problems

The main suite has 109 pairs against faer and six against independent
references. The small suite ran in five processes on each core type.
The closest main comparison was single-thread GEMM at order 512.
The narrowest lead over faer was 0.25%, small enough to change
with machine load.

Each time is the median of process medians, in time per call. The first
row reports **one fit** from a batch of 10,000 QR problems. For each run
we divide baseline time by LinearSpan time, then report the median and
range of those ratios. We use unrounded values to decide each comparison.

| Workload | Threads | Baseline | LinearSpan | Baseline time | Ratio (range) | Always faster |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| QR, 10,000 distinct 20 × 5 matrices | 1 | faer | 330.15 ns | 2.00 µs | 6.063 (5.905–6.102) | Yes |
| Weighted Gram, 50,000 × 20 | 1 | faer | 654.36 µs | 1.672 ms | 2.552 (2.535–2.560) | Yes |
| Diagonal plus BᵀB/251, 252 × 1,000 | 1 | faer | 3.781 ms | 3.884 ms | 1.026 (1.025–1.032) | Yes |
| Weighted Gram, 50,000 × 20 | 4 | faer | 646.39 µs | 2.067 ms | 3.199 (2.861–3.319) | Yes |
| Diagonal plus BᵀB/251, 252 × 1,000 | 4 | faer | 1.117 ms | 1.331 ms | 1.198 (1.154–1.210) | Yes |
| GEMM, 128 | 1 | faer | 53.90 µs | 56.27 µs | 1.044 (1.023–1.047) | Yes |
| GEMM, 256 | 1 | faer | 434.65 µs | 457.29 µs | 1.049 (1.038–1.058) | Yes |
| GEMM, 512 | 1 | faer | 3.668 ms | 3.696 ms | 1.012 (1.002–1.022) | Yes |
| Cholesky, 512 | 1 | faer | 819.08 µs | 1.035 ms | 1.261 (1.258–1.268) | Yes |
| SymEig, 512 | 1 | faer | 14.863 ms | 22.304 ms | 1.491 (1.467–1.501) | Yes |
| GEMM, 1,024 | 1 | faer | 29.471 ms | 30.464 ms | 1.038 (1.034–1.040) | Yes |
| LU, 1,024 | 1 | faer | 12.286 ms | 13.419 ms | 1.094 (1.091–1.106) | Yes |
| SymEig, 1,024 | 1 | faer | 101.497 ms | 130.684 ms | 1.287 (1.286–1.295) | Yes |
| Thin SVD, 1,024 | 1 | faer | 264.311 ms | 320.461 ms | 1.206 (1.205–1.212) | Yes |
| GEMM, 128 | 4 | faer | 19.62 µs | 24.77 µs | 1.271 (1.190–1.304) | Yes |
| GEMM, 256 | 4 | faer | 121.70 µs | 132.17 µs | 1.093 (1.070–1.110) | Yes |
| GEMM, 512 | 4 | faer | 955.26 µs | 961.15 µs | 1.004 (1.004–1.019) | Yes |
| Cholesky, 512 | 4 | faer | 370.40 µs | 696.05 µs | 1.831 (1.782–1.895) | Yes |
| SymEig, 512 | 4 | faer | 10.175 ms | 16.639 ms | 1.606 (1.591–1.902) | Yes |
| GEMM, 1,024 | 4 | faer | 7.561 ms | 7.888 ms | 1.045 (1.040–1.048) | Yes |
| LU, 1,024 | 4 | faer | 4.149 ms | 7.188 ms | 1.732 (1.717–1.796) | Yes |
| SymEig, 1,024 | 4 | faer | 43.237 ms | 67.378 ms | 1.526 (1.421–1.635) | Yes |
| Thin SVD, 1,024 | 4 | faer | 116.054 ms | 154.200 ms | 1.291 (1.234–1.329) | Yes |
| Banded factor and solve, 100,000 | 1 | penta-ldl-proxy | 981.78 µs | 1.168 ms | 1.185 (1.159–1.201) | Yes |
| 50 × 50 grid, Jacobi-PCG | 1 | jacobi-pcg-proxy | 1.500 ms | 1.668 ms | 1.109 (1.106–1.112) | Yes |

### External comparisons

Across all four suites, LinearSpan won 263 of 271 pairs. Each driver
counts separately, even when drivers share a numerical backend.
[Group by workload](#comparing-all-scheduled-rivals) to check whether a
result held against every scheduled driver for the same input.

| Baseline | Always faster | Tied or slower at least once | Failed validation |
| --- | ---: | ---: | ---: |
| faer | 68 / 71 | 3 | 0 |
| ndarray | 16 / 17 | 1 | 0 |
| nalgebra | 46 / 48 | 1 | 1 |
| NumPy | 68 / 70 | 2 | 0 |
| SciPy drivers | 30 / 30 | 0 | 0 |
| ndarray-linalg | 21 / 21 | 0 | 0 |
| Eigen | 13 / 13 | 0 | 0 |
| CHOLMOD | 1 / 1 | 0 | 0 |

The nalgebra thin SVD at order 1,024 failed the normalized error limit of
1e-12 in all three runs (seed `345195328`, measured 1.125e-10,
LinearSpan 2.751e-15). That comparison has no speed ratio. This result
applies to one input, version and driver configuration.

LinearSpan won 45 of 46 one-thread pairs against NumPy and
23 of 24 four-thread pairs. The NumPy timer includes Python calls,
NumPy dispatch and result handling. An empty Python function in the same
loop took 9.67–10.75 ns per call on one thread. We subtract no overhead.
Both GEMM implementations reuse output storage.

The table shows every NumPy timing miss and selected wins. Each time
is the median of three run medians. The two time columns are
summarized independently. Wins count paired runs.

| Workload | Threads | LinearSpan | NumPy | Runs won |
| --- | ---: | ---: | ---: | ---: |
| Dot, 4,099 elements | 1 | 354.29 ns | 600.93 ns | 3 / 3 |
| Dot, 1,000,000 elements | 1 | 353.29 µs | 346.73 µs | 0 / 3 |
| GEMV, 252 × 1,000 | 1 | 15.79 µs | 17.19 µs | 3 / 3 |
| GEMM, 8 | 1 | 20.20 ns | 471.85 ns | 3 / 3 |
| GEMM, 1,024 | 1 | 29.997 ms | 31.092 ms | 3 / 3 |
| LU and one solve, 256 | 1 | 252.06 µs | 304.85 µs | 3 / 3 |
| LU and one solve, 1,024 | 1 | 12.776 ms | 13.219 ms | 3 / 3 |
| L2 norm, 17 elements | 1 | 2.81 ns | 477.03 ns | 3 / 3 |
| GEMM, 1,024 | 4 | 7.580 ms | 7.730 ms | 3 / 3 |
| LU and one solve, 256 | 4 | 203.18 µs | 257.44 µs | 3 / 3 |
| LU and one solve, 1,024 | 4 | 4.320 ms | 5.020 ms | 2 / 3 |

The LU comparison permutes the input rows to exercise pivot selection.
The main suite times factorization alone on a different matrix.

### First run and recheck

The first series at `87dfc5e` passed 97 of the 98 required ecosystem
pairs. LinearSpan won all 115 main pairs and all 20 small pairs on
both core types. Across the ecosystem schedules it won 263 of 271
pairs and 70 of 77 workloads.

One four-thread comparison blocked release. For LU with one solve at
order 512 against ndarray-linalg, LinearSpan's time divided by baseline
time was 0.363×, 6.241×, 0.362× in successive runs. In the middle run,
the first LinearSpan process took 25.15, 28.74 and 22.15 ms.
The second took 1.04, 0.69 and 0.67 ms. The relative residual was
1.04e-15. NumPy also had a slow block in another comparison. In the
first run of four-thread GEMM at order 128, its two process medians
differed by a factor of 231. We retained both sets of samples.

The original scheduler measurements came from later calls. They
cannot identify the cause of either delay. We added observations
around each four-thread block, outside the timers. In 32 diagnostic
repeats of the LU comparison with the same input and executables,
the median time ratio was 0.365× and the largest was 0.425×.
These repeats contribute no votes.

We then ran one complete recheck at `3b5149c` with the same executable
digests, inputs, sample counts, ordering and CPU masks. The LU ratios
were 0.366×, 0.363× and 0.368×. The recheck met the release limit
using its own samples. The solver code was unchanged and the cause
of the original delay remains unknown.

### Scheduling diagnostic

Before the recheck, we also repeated all four ecosystem suites at
`87dfc5e` with the same builds, seeds and input hashes.
We removed `--single-cpu 2` so the scheduler could move one-thread jobs
among CPUs 0–3. Four-thread jobs kept the same mask. This repeat won
258 of 271 pairs and 65 of 77 workloads. It stays separate from
the initial series and the recheck.

For each side of each of the 201 valid one-thread comparisons, divide
the median absolute deviation of the three process medians by their
median. The median of these 402 relative deviations was
0.25% with one core selected and 0.79% with four available.
One-thread wins changed from 197 to 190 and four-thread wins
from 66 to 68. Small differences can change sign across
independent runs even with the same mask. For the 17-element norm
against nalgebra, the three ratios with the wider mask were
4.657×, 0.830×, 1.244×. On CPU 2 they were
1.304×, 1.303×, 1.293× in the initial series.

### What the Python call costs

Before the [long-dot reduction changed](../architecture/numerics.md#when-a-long-dot-product-needs-an-exact-sum),
a separate diagnostic on CPU 2 used the same 4,099-element fixture and
the OpenBLAS `ddot` entry point loaded by NumPy. A native loop called
`ddot` on the same two arrays as the Python calls. All input buffers were
64-byte aligned. We measured four paths in shuffled order and immediately
repeated each group in reverse. After four warm-up groups, each process
recorded 31 such pairs of groups with 256 calls per batch.

Across seven processes, median times were 751 ns for the earlier dot, 599 ns
for `np.dot(x, y)`, 520 ns for `x.dot(y)` and 324 ns for direct `ddot`.
The median paired difference between `np.dot` and `ddot` was 276 ns.
It includes Python dispatch, result handling and differences between the
timing loops. The three NumPy paths returned identical bits. At 1,024
elements, LinearSpan took 147 ns and `np.dot` took 296 ns. These figures
describe one machine and one build. Only the public calls count in the
comparison table.

### Numerical checks

The run at `3b5149c` passed 6 NIST datasets, 13 faer differential cases,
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
at `3b5149c` uses the 50,000 × 20 column-major design and signed weights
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

## Short dot product regression

The [cross-crate test](../../../crates/linearspan-blas/tests/short_dot.rs)
replays [issue #2](https://github.com/EthanNOV56/LinearSpan/issues/2).
Ordinary tests check the result bits against four scalar FMA chains.
The separate latency test reports the median of eleven batches of one
million calls after two warm-ups. It checks the result outside the timer.

On Linux x86-64 with AVX2 and FMA, choose an available CPU and run both
builds on that CPU. The release profile uses thin LTO and one codegen unit.

```sh
export RUSTFLAGS="-C target-feature=+avx2,+fma"
taskset -c 2 cargo test --release -p linearspan-blas --test short_dot -- --ignored --nocapture
taskset -c 2 cargo test --release -p linearspan-blas --no-default-features --test short_dot -- --ignored --nocapture
```

Repeat six times, alternating build order, then compare the median of
the six process medians at each length. Repeat after `unset RUSTFLAGS`
to check portable dispatch. Use the same compiler, CPU and test source
on both revisions. Shared CI runner timings are diagnostic only.

## Kernel latency in 0.1.2

The [latency tests](../../../crates/linearspan/tests/kernel_latency.rs)
cover issues #3–#7. These are Linux x86-64 measurements on an Intel Core
Ultra 9 285H with Rust 1.100.0, thin LTO, one codegen unit, default SIMD,
Serde and Rayon. Run the two commands below three times, alternating
versions. For 0.1.1, copy the test file and omit `grouped_sums` and the
refined solve in `hp_filter`, which call new APIs.

```sh
taskset -c 0 cargo test --release -p linearspan --features serde,rayon --test kernel_latency -- --ignored --skip concurrent --nocapture --test-threads=1
taskset -c 0-3 cargo test --release -p linearspan --features serde,rayon --test kernel_latency -- --ignored concurrent --nocapture
```

Times below are nanoseconds per call. Each process takes the median
of 15 batches after warm-up, or 25 batches of 64 untouched LU factors
for the first read. The table reports the median of three processes.
For concurrent reads it uses the median of all twelve thread results.

| Operation | 0.1.1 | 0.1.2 |
| --- | ---: | ---: |
| Owned GEMM, orders 1 / 2 / 3 | 41.78 / 42.58 / 49.26 | 17.00 / 18.70 / 27.32 |
| Reused GEMM, orders 1 / 2 / 3 | 27.22 / 31.96 / 39.03 | 5.50 / 9.33 / 15.16 |
| Reused GEMM, orders 4 / 8 / 16 | 11.56 / 19.04 / 113.96 | 9.53 / 22.34 / 121.45 |
| Reused GEMM, orders 32 / 64 | 881 / 7,579 | 904 / 7,593 |
| Reused GEMM, orders 128 / 256 | 53,824 / 430,394 | 55,725 / 444,190 |
| LU, order 100, factor only / factor and read | 27,465 / 28,078 | 27,692 / 28,338 |
| First / repeated / concurrent log determinant | 610 / 579 / 578 | 652 / 0.25 / 0.20 |
| HP factor, 250 rows, λ = 0 / 1,600 / 14,400 | 2,746 / 53,621 / 63,953 | 2,851 / 4,816 / 5,151 |
| HP solve, same systems, reused factor | 2,531 / 627 / 626 | 2,531 / 627 / 627 |
| HP solve with refinement, same systems | — | 4,107 / 5,549 / 5,549 |

Checking all active GEMM inputs adds work. The largest slowdown above
was 17% at order 8. Cached LU reads measure loop throughput, including
the cache check. The LU object grew from 88 to 112 bytes on this target,
and the first read took 7% longer.

For 8,192 terms the slice and incremental sums took 5.90 and 5.91 µs.
With 64 interleaved groups, independent states took 7.82 µs versus
33.20 µs for packing into a reusable array and summing each slice.
No group required exact replay in this timing case.

For the 250-row HP input with λ = 14,400, the maximum absolute error
against 85-digit elimination on the binary64 inputs fell from
2.00 × 10⁻¹¹ to 8.85 × 10⁻¹⁶ with refinement. Refinement is opt-in and
requires the original bands. The [allocation test](../../../crates/linearspan-sparse/tests/zero_alloc_sparse.rs)
checks warmed solves on both a tridiagonal system and an HP system.

## 0.1.4 improvements on 2026-12-20

The 0.1.4 optimization cycle landed on `main` across checked AVX2 GEMV
(`21957d0`), fused single-`KC` GEMM pack+check and CPUID cache-derived
`MC`/`NC` blocking (`d432e68`, `8ccaf06`), and 1-stage `ThinSvd`
bidiagonalization and `WorkspaceFrame` panel staging (`c488d09`,
`44185b6`), followed by the `SymEig` threshold fix (`9fd3305`).

- **Machine & build.** Same Linux x86-64 Intel Core Ultra 9 285H host
  with AVX2 and FMA, Rust 1.100.0, `cargo build --release --locked -p
  linearspan-bench --features ndarray-linalg` (opt-level 3, thin LTO, 1
  CGU), CPU 2 for one-thread ecosystem runs and CPUs 0–3 for four-thread
  runs, with NumPy 2.5.5, SciPy 1.18.1, Eigen 3.4.0 and CHOLMOD 5.3.4.
- **Verification at `8ccaf06`.** `just ci`, `just lint-no-simd`, `just
  miri` (92 core + 126 BLAS tests), `just miri-avx2` (126 BLAS tests),
  and the release oracle suites all passed (NIST StRD 6/6, faer 0.23
  13/13, AMD 4/4, NumPy/SciPy 37/37, analytic 19/19).
- **Full 4-suite ecosystem check (`v0.1.3` vs `8ccaf06`, 3 runs).**
  `compare_benchmarks.py --release-0-1 --all-rivals` passed with exit
  code 0, 0 `OVER`, and 0 LinearSpan validation failures (89/98 required
  wins with 9 `WITHIN`, and 167/173 follow-up wins with 5 `WITHIN` and
  1 invalid baseline [nalgebra `ThinSvd 1024`]).

Selected side-by-side 3-run ecosystem medians (`v0.1.3` vs `8ccaf06`):

| Workload | Threads | Baseline | `v0.1.3` | `8ccaf06` | Change | Ratio vs baseline |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| GEMV, 252 × 1,000 (C) | 1 | NumPy | 16.97 µs | 15.06 µs | −11.3% | 0.741× (loss → win) |
| GEMV, 252 × 1,000 (C) | 1 | faer | 16.92 µs | 15.08 µs | −10.9% | 0.599× |
| GEMM, 256 × 256 (F) | 1 | faer | 458.30 µs | 453.04 µs | −1.15% | 0.992× (loss → win) |
| Thin SVD, 128 × 128 (F) | 1 | faer | 1,132.7 µs | 1,111.3 µs | −1.89% | 0.659× |
| Thin SVD, 256 × 256 (F) | 1 | faer | 5,613.4 µs | 5,460.1 µs | −2.73% | 0.656× |
| Thin SVD, 512 × 512 (F) | 1 | faer | 31,879.3 µs | 31,536.4 µs | −1.08% | 0.702× |
| Thin SVD, 1,024 × 1,024 (F) | 1 | faer | 263.28 ms | 257.37 ms | −2.25% | 0.792× |
| Thin SVD, 256 × 256 (F) | 4 | faer | 5,166.3 µs | 4,582.8 µs | −11.30% | 0.567× |
| Thin SVD, 512 × 512 (F) | 4 | faer | 21,872.6 µs | 18,779.0 µs | −14.14% | 0.558× |
| Thin SVD, 1,024 × 1,024 (F) | 4 | faer | 122.59 ms | 114.57 ms | −6.54% | 0.721× |

The `8ccaf06` full 4-suite check flagged one regression: four-thread
`SymEig 256 × 256` slowed from 2,077.6 µs (0.528× vs faer) to 3,862.8 µs
(worst 1.239× vs faer, 1.387× vs NumPy) because `c488d09` lowered
`tridiag::PARALLEL_SYMV_MIN` from 384 to 256 and relaxed the batch guard
in `symeig.rs` from `>` to `>=`, launching three tiny parallel barriers
even though `tridiag.rs` still ran zero parallel SYMVs at order 256.
Commit `9fd3305` restored `PARALLEL_SYMV_MIN = 384` and the strict `>`
batch guard, verified by interleaved four-thread ecosystem runs on CPUs
0–3 (targeted re-measurement rather than a second full 4-suite rerun):

- **4T `SymEig 256 × 256` (F, owned):** `2,431–2,712 µs` at `8ccaf06` →
  `2,163–2,206 µs` at `9fd3305` (`min 2,103 µs`, `0.577×` vs faer,
  `0.763×` vs NumPy; bimodal spikes eliminated).
- **4T `SymEig 512 × 512` (F, owned):** `7,894–7,978 µs` at `9fd3305`
  (`min 7,453 µs`, `0.481×` vs faer, `0.631×` vs NumPy).

## Current comparison protocol

The [case list](../../../tools/benchmark_cases.tsv) has 115 required pairs and 11
one-sided observations in the full suite. The small suite has 20 pairs.
Before either suite starts, LinearSpan and faer each run 20 untimed
128 × 128 matrix multiplications, alternating which library goes first.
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

Keep the same `Cargo.lock` across all suites. Build the C++ worker
first, then keep the same LAPACK-enabled Rust
executable for all four suites. Use a fresh directory for each series.
The example uses Bash and Linux CPU affinity. Choose an available
core for single-thread comparisons and a four-core mask for the other
comparisons. To reproduce the scheduling diagnostic, repeat all four
suites in a separate directory without `--single-cpu 2`.

```bash
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
[ -f Cargo.lock ] || cargo generate-lockfile
just bench-eigen --smoke
cargo build --release --locked -p linearspan-bench --features ndarray-linalg
out=$(mktemp -d target/rivals.XXXXXX)
for suite in ecosystem scipy ndarray-linalg eigen; do
    flags=()
    if [[ $suite != ecosystem ]]; then flags+=("--$suite"); fi
    for run in 1 2 3; do
        stem="$out/$suite-$run"
        rc=0
        taskset -c 0-3 python3 -B tools/benchmark_ecosystem.py --single-cpu 2 --profile "${flags[@]}" \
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
mask for the host. Start with the same `Cargo.lock` as the ecosystem
comparison. The SciPy command requires a `python3` environment with
NumPy and SciPy. These commands cover the numerical checks and the main
and small suites. Run the [four ecosystem suites](#comparing-all-scheduled-rivals)
with their shared release executable separately.

```sh
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
[ -f Cargo.lock ] || cargo generate-lockfile
cargo build --release --locked -p linearspan-bench
bin=target/release/linearspan-bench
"$bin" --oracles
"$bin" --scipy
mkdir -p target/measurements
for run in 1 2 3; do
    taskset -c 0-3 "$bin" --bench-tsv > "target/measurements/full-$run.tsv"
done
for cpu in 2 8; do
    for run in 1 2 3 4 5; do
        taskset -c "$cpu" "$bin" --bench-small-tsv > "target/measurements/small-$cpu-$run.tsv"
    done
done
python3 tools/compare_benchmarks.py --strict --runs 3 target/measurements/full-*.tsv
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
