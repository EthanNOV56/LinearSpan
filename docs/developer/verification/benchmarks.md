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

## Post-0.1.4 expanded suite baseline on 2026-12-20

Following the `0.1.4` release (`7eec374`), commits `c6637cb`, `962a8e4`
and `5934e73` expanded the benchmark harness to eight comparison stacks:
paired `Unpivoted QR` in Regimes 2–3, a 46-pair Regime 5 suite for
newly shipped `v0.1.4` APIs (`--bench-v014-tsv`), 1T GFLOP/s crossover,
layout, aspect-ratio and 3D Poisson stage sweeps (`--sweeps-tsv`), plus
expanded SciPy (51 pairs) and Eigen 3.4 + CHOLMOD 5.3.4 (36 pairs, 1T
and 4T) ecosystem schedules. All measurements below were collected on
clean `HEAD = 5934e73`.

- **Machine & OS.** Intel Core Ultra 9 285H (16 cores / 16 threads,
  AVX2 + FMA, no AVX-512; L1d 480 KiB / 12, L1i 768 KiB / 12, L2 28 MiB
  / 9, L3 24 MiB shared) on Linux `7.0.0-48-generic` `x86_64`.
- **Compilers & libraries.** `rustc 1.100.0 (0ef1bc386 2026-11-09)`,
  `faer 0.23.2`, `nalgebra 0.34.2`, `ndarray 0.17.2`, `amd 0.2.2`,
  `ndarray-linalg 0.18.1` (linked against system `OpenBLAS 0.3.32`),
  Python `3.14.0`, `NumPy 2.5.5` (`scipy-openblas 0.3.34.237.2`),
  `SciPy 1.18.1`, `Eigen 3.4.0` + OpenMP (`g++ 15.2.0` with
  `-std=c++20 -O3 -DNDEBUG -march=native -fopenmp`) and `SuiteSparse
  CHOLMOD 5.3.4`.
- **Single-run disclosure (`runs=1`) & caveats.** Every suite in this
  baseline ran **once** (`runs=1`, 4–10 samples per pair; `taskset -c 0-3`
  for multi-thread / main isolation and `--single-cpu 2` or `taskset -c 2`
  for 1T pinning). This is a **single-run diagnostic sweep**, not a
  formal 3-run release vote; ratios within roughly 2–5% of `1.00×` lie
  within single-run thermal and turbo variance. Two 4T baseline medians
  also experienced runtime stalls and are reported alongside min-to-min
  ratios:
  - *4T `GEMM 512 × 512` vs Eigen 3.4 + OpenMP:* 5 of 6 Eigen samples
    hit `libgomp` barrier/spin outliers (`15.8–28.5 ms`, inflating the
    median to `18.94 ms`, `0.051×` median ratio); fastest samples give
    `960.5 µs` vs `1,243.3 µs` (**`0.772×`** min-to-min, still a
    LinearSpan win). Eigen 3.4 also runs `LLT`, `PartialPivLU`,
    `SelfAdjointEigenSolver`, `ColPivHouseholderQR` and `rankUpdate`
    effectively single-threaded under OpenMP.
  - *4T `Least squares 50,000 × 20` vs `ndarray-linalg` + OpenBLAS
    0.3.32:* 5 of 8 OpenBLAS samples stalled at `33.4–48.0 ms` (median
    `40.48 ms`, `0.088×` median ratio); fastest samples give `2,717.2 µs`
    vs `4,655.5 µs` (**`0.584×`** min-to-min, still a LinearSpan win).
  - *1T `ThinSvd 1,024 × 1,024` vs `nalgebra 0.34.2`:* baseline failed
    numerical validation (`fail-baseline`, normalized error `1.125e-10`
    vs LinearSpan `2.305e-15`) and is excluded from comparable pairs.
- **Verification on `5934e73`.** `just ci` (`fmt`, `clippy -D warnings`,
  `policy`, `deny`, `doc-check`, `check`, `msrv 1.88`, `test`,
  `test-no-simd`, `test-serde`), `just lint-no-simd`, `just miri` (92
  core + `zero_alloc_arena` + 126 BLAS), `just miri-avx2` (126 BLAS),
  `unittest` (56/56), `linearspan-bench --oracles` (NIST StRD 6/6,
  `faer 0.23` 13/13, AMD 4 patterns) and `linearspan-bench --scipy`
  (NumPy/SciPy 60/60, analytic/exact 24/24) all passed with zero
  LinearSpan validation failures across all benchmark suites.

| Executable | SHA-256 on `5934e73` |
| --- | --- |
| `linearspan-bench` (default features: main, v0.1.4, sweeps, ordinary & SciPy ecosystem) | `6b1f6dafef0dd88c398411deb4a05d7b290ae6318755b6d4aad2ee7c4a23e8ee` |
| `linearspan-bench` (`--features ndarray-linalg`: Eigen/CHOLMOD & `ndarray-linalg` suites) | `56d8e1d9f18bc2949a11f5e24748fd225497dc4ccf3d34d64ae022e9cffe8e3b` |
| `linearspan-eigen` (`eigen.cpp`, `g++ 15.2.0` `-O3 -march=native -fopenmp`) | `bf7aca42e51c65bf5134d4b75b9e439f5c989179585d54e7b5d4dec98daf99b6` |

### Eight-stack summary (`runs=1`, `HEAD = 5934e73`)

Convention in this section: **ratio = `LinearSpan median / baseline
median`** (`< 1.000×` = LinearSpan faster [Win]; `>= 1.000×` = slower
or tied [Loss/Tie]).

| Suite | Comparable valid pairs | Wins (`< 1.0×`) | Losses / ties (`>= 1.0×`) | Geomean (`ls / base`) | Validation failures |
| --- | ---: | ---: | ---: | ---: | --- |
| Main Rust suite — Regimes 1–4 *(incl. 10/10 newly paired `Unpivoted QR`)* | 125 *(+1 one-sided)* | 124 | 1 | 0.441× | 0 |
| Regime 5 `v0.1.4` APIs (`--bench-v014-tsv`, 1T) | 46 | 12 | 34 | 1.615× *(1.622× embedded)* | 0 |
| Main Rust suite — All (Regimes 1–5) | 171 *(+1 one-sided)* | 136 | 35 | 0.626× | 0 |
| High-signal sweeps (`--sweeps-tsv`, 1T) | 63 *(+2 numeric-only ref)* | 44 | 19 | — | 0 |
| Ordinary ecosystem (`faer`, `nalgebra`, `ndarray`, `NumPy`, 1T & 4T) | 205 *(+1 `nalgebra` invalid)* | 199 | 6 | 0.460× | 1 (`nalgebra` `fail-baseline`) |
| SciPy ecosystem (`--scipy`, 1T & 4T) | 51 | 36 | 15 | 0.805× | 0 |
| `ndarray-linalg` + OpenBLAS 0.3.32 (`--ndarray-linalg`, 1T & 4T) | 21 | 21 | 0 | 0.342× *(min 0.365×)* | 0 |
| Eigen 3.4.0 + CHOLMOD 5.3.4 (`--eigen`, 1T & 4T) | 36 | 31 | 5 | 0.580× *(min 0.618×)* | 0 |

Breakdown of the Eigen + CHOLMOD suite: **CHOLMOD 5.3.4 (1T)** won
**1 / 1** (`Grid 50×50 direct SPD`: `833.1 µs` vs `958.1 µs`, `0.870×`),
**Eigen 4T** won **13 / 13** (geomean `0.352×` median / `0.425×`
min-to-min), and **Eigen 1T** won **17 / 22** (5 losses; geomean
`0.765×` median / `0.760×` min-to-min; `Grid 50×50 direct SPD` `0.914×`
vs `SimplicialLLT`, BLAS-3 GEMM/Gram/SYRK `0.685×–0.951×`).

In Main Regimes 1–4, LinearSpan won **10 / 10** newly paired `Unpivoted
QR` cases against `faer 0.23.2` (`0.624×` 1T and `0.449×` 4T on
`50,000 × 20`; `0.603×`, `0.674×`, `0.937×`, `0.996×` 1T and `0.177×`,
`0.273×`, `0.479×`, `0.965×` 4T on `N = 128..1024`), with one R1–R4
miss: 1T `GEMM N=128` (`55.38 µs` vs `54.78 µs`, `1.011×`). Note on
self-scaling: 4T `Unpivoted QR 50kx20` (`6.04 ms`) is currently slower
than 1T (`4.88 ms`) even though it beats `faer` (`13.44 ms`).

In the Ordinary Ecosystem suite, the 6 misses (`>= 1.0×`) were 1T
`L2 norm n=17` vs `nalgebra` (`1.307×`, `2.82 ns` vs `2.16 ns`) and
`ndarray` (`1.005×`), 1T `Dot n=4099` vs `faer` (`1.069×`), 1T `GEMM
128×128 F` vs `faer` (`1.017×`), 1T `Dot n=1000000` vs `NumPy`
(`1.003×`) and 4T `GEMM 256×256 F` vs `faer` (`1.002×`).

### Key measured losses and sweep cliffs (`5934e73`)

| Category | Workload | Baseline | LinearSpan | Baseline time | Ratio (`ls / base`) | Diagnosis / caveat |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Non-symmetric Schur | `RealSchur 256×256` (1T) | `scipy-schur` / `faer` / `Eigen` | 260.1–277.4 ms | 17.23 / 25.30 / 74.24 ms | **16.100×** / **10.278×** / **3.640×** | Unblocked Hessenberg + single-bulge QR; largest algorithmic gap |
| Non-symmetric Schur | `RealSchur 64×64` (1T) | `Eigen` / `scipy-schur` / `faer` | 4.65–5.19 ms | 0.51 / 0.63 / 1.76 ms | **9.908×** / **8.203×** / **2.649×** | Same `RealSchur` bottleneck at smaller `N` |
| Level-3 `trsm` / `trmm` | `trsm_lower_t_right` `N=128 / 256 / 512` (1T) | `faer` | 302.8 / 1,437 / 7,442 µs | 42.6 / 304.8 / 2,734 µs | **7.105×** / **4.715×** / **2.722×** | Severe right-transpose TRSM bottleneck |
| Level-3 `trsm` / `trmm` | `trsm_lower_left` `N=256 / 512` & `trmm_*` `N=128..512` (1T) | `faer` | 68.5–6,696 µs | 38.2–2,662 µs | **1.442×–2.540×** | Leaves GEMM throughput unused in triangular panel updates |
| Generalized SymEig | `GenSymEig 128 / 256` (1T) | `scipy-eigh-gen` / `Eigen` | 1.30 / 8.00 ms | 0.90–0.99 / 4.23–6.45 ms | **1.439×–1.880×** / **1.300×–1.239×** | Parity vs `faer` at `256` (`1.004×`), held back by triangular transforms |
| Toeplitz & Durbin | `Toeplitz solve` & `Durbin` `n=100 / 300 / 1000` (1T) | `scipy-toeplitz*` | 48.5–4,304 µs | 16.9–838.4 µs | **2.865×–5.134×** | Scalar Levinson inner loop; loses to `faer` dense LLT at `n=100, 300` (`1.54×–2.06×`), wins at `n=1000` (`0.626×` / `0.712×`) |
| Compensated / EFT | `Cholesky solve_refined_into` `N=128 / 512` (1T) | `faer` *(unrefined)* | 304.6 µs / 4.49 ms | 3.25 µs / 40.40 µs | **93.780×** / **111.031×** | Baseline is unrefined `llt.solve`; 4.5 ms reflects unvectorized EFT residual |
| Compensated / EFT | `compensated_dot n=4099` (1T) | `faer` *(uncompensated)* | 3.02 µs | 0.35 µs | **8.573×** | Baseline is plain dot; scalar EFT loop |
| 2D elementwise BLAS | `mat_add_into` / `mat_axpy_in_place` `N=256, 1024` (1T) | `faer` | 36.4–1,586 µs | 19.1–764.7 µs | **1.829×–2.113×** | Separate finite check doubles DRAM bandwidth on streaming 2D ops |
| Indefinite & 4T `SymEig` | `SymEig nearest_psd 256` (1T) / `SymEig 512` (4T) | `scipy-eigh-psd` / `faer` / `scipy-evd` | 7.40–7.55 ms / 13.55 ms | 4.78 / 5.40 / 10.13 ms | **1.580×** / **1.371×** / **1.338×** | Indefinite `256` (`7.40 ms`) takes 2.1× SPD `sqrt_psd 256` (`3.52 ms`) |
| Sparse iterative & CSR | `Grid 50×50 Jacobi-CG` (1T) & `spmv`/`spmm_csr` (1T) | `Eigen` / `scipy-spmv`/`spmm` | 1,040 µs / 22.8–177.9 µs | 930.0 µs / 18.8–143.1 µs | **1.119×** / **1.133×–1.244×** | Identical CG residual (`9.124e-11`); CSR inner-loop gap vs Eigen & SciPy (`spmm` beats `faer` `0.440×–0.484×`) |

#### High-signal sweep cliffs (`--sweeps-tsv`, 1T pinned CPU 2)

- **GEMM remainder tails (`N = 4..65`):** `Cholesky in-place` wins
  **13 / 13** (`2.8×–11.7×` faster than `faer`, peaking at `26.98
  GFLOP/s` at `N=64`), whereas `GEMM` wins **7 / 13** and drops sharply
  off `MR=8, NR=6` tile multiples and at the `STREAM_DIM_MAX=32`
  compact-to-packed crossover:

| `N` | LinearSpan (µs) | LS GFLOP/s | `faer` (µs) | `faer` GFLOP/s | Ratio (`ls / faer`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.108 | 32.04 | 0.074 | 46.48 | **1.451×** |
| 31 | 1.386 | 42.99 | 0.987 | 60.34 | **1.403×** |
| 33 | 1.584 | 45.37 | 1.225 | 58.68 | **1.293×** |
| 63 | 8.186 | 61.09 | 7.218 | 69.28 | **1.134×** |
| 65 | 9.297 | 59.08 | 8.249 | 66.59 | **1.127×** |

- **All-8 C/F layout triples (`GEMM N=64` & `N=256`):** At `N=64`,
  homogeneous `FFF` (`72.42 GFLOP/s`) and `CCC` (`72.25 GFLOP/s`) beat
  `faer`, but **all 6 mixed C/F triples lose** (`1.018×–1.201×`), with
  worst-case `FCC` (`8.91 µs`, `58.85 GFLOP/s` vs `faer` `7.42 µs`,
  **`+23.1%`** latency vs `FFF`). At `N=256`, packed panels amortize the
  overhead to `+6.9%` worst-case (`70.60–75.50 GFLOP/s`), winning 7 / 8
  triples (`CFC` tie at `1.001×`).
- **Rectangular aspect ratios (8W / 3L):** Wins on `ColPivQr`,
  `ThinSvd`, `UnpivotedQr` (tall-skinny) and `GEMM (10000×16)*(16×16)`
  (`0.209×–0.905×`); losses on `GEMM (4096×32)*(32×32)` (`1.179×`),
  `GEMM (100×500)*(500×100)` (`1.085×`) and `UnpivotedQr 100×500`
  (`1.051×`).
- **3D 7-point Poisson sparse Cholesky (`n=16, N=4096`):**

| Stage (`N=4096`) | LinearSpan | Baseline | Ratio (`ls / base`) |
| --- | ---: | ---: | ---: |
| `[1/6]` AMD ordering (vs `amd 0.2.2`) | 983.9 µs | 1,560.8 µs | **0.630×** |
| `[2/6]` Symbolic analysis (vs `faer`) | 340.3 µs | 1,951.3 µs | **0.174×** |
| `[3/6]` Total factor (vs `faer` total; numeric-only `3,431.4 µs`) | 6,280.5 µs | 5,653.6 µs | **1.111×** |
| `[4/6]` Single-RHS `solve(1)` (vs `faer`) | 112.2 µs (10.10 GF/s) | 217.9 µs (5.20 GF/s) | **0.515×** |
| `[5/6]` Multi-RHS `solve(K=16)` (vs `faer`) | 1,757.0 µs (10.32 GF/s) | 1,161.4 µs (15.62 GF/s) | **1.513×** |
| Factor fill `nnz(L)` | 283,385 | 394,709 (`faer`) | **−28.2%** |

At `N=4096`, LinearSpan wins ordering, symbolic analysis, single-RHS
solve and fill, while simplicial CSC loses numeric-factor throughput on
wider 3D fronts and unblocked `solve(K=16)` stays flat near `10.3 GF/s`
instead of blocking across RHS columns.

### Reproducing the expanded post-0.1.4 suites

```sh
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cargo build --release --locked -p linearspan-bench
bin=target/release/linearspan-bench

# Extended oracle gates (60/60 NumPy/SciPy + 24/24 analytic/exact)
"$bin" --oracles
"$bin" --scipy

# Regime 5 v0.1.4 suite, high-signal sweeps, and expanded main suite
taskset -c 0-3 "$bin" --bench-v014-tsv > target/v014_bench.tsv
taskset -c 2 "$bin" --sweeps-tsv > target/sweeps.tsv
taskset -c 0-3 "$bin" --bench-tsv > target/main_bench.tsv

# Expanded SciPy ecosystem (51 pairs)
taskset -c 0-3 python3 -B tools/bench/benchmark_ecosystem.py --single-cpu 2 --scipy \
    > target/ecosystem_scipy.tsv 2> target/ecosystem_scipy.jsonl

# Native Eigen 3.4 + CHOLMOD 5.3.4 (36 pairs) and ndarray-linalg + OpenBLAS (21 pairs)
just bench-eigen --smoke
cargo build --release --locked -p linearspan-bench --features ndarray-linalg
taskset -c 0-3 python3 -B tools/bench/benchmark_ecosystem.py --single-cpu 2 --eigen \
    > target/ecosystem_eigen.tsv 2> target/ecosystem_eigen.jsonl
taskset -c 0-3 python3 -B tools/bench/benchmark_ecosystem.py --single-cpu 2 --ndarray-linalg \
    > target/ecosystem_ndarray_linalg.tsv 2> target/ecosystem_ndarray_linalg.jsonl
```

## Current comparison protocol

The [case list](../../../tools/bench/benchmark_cases.tsv) has 115 required pairs and 11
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

The [separate catalog](../../../tools/bench/ecosystem_plan.py) defines 206 required pairs,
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

The [driver](../../../tools/bench/benchmark_ecosystem.py) generates each binary64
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

The [untimed checks](../../../tools/bench/ecosystem_validation.py) require finite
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

`just bench-ecosystem --scipy` runs 51 separate pairs. The ordinary ecosystem
suite requires only NumPy. The specialist suite imports SciPy in the Python
workers and records its version, BLAS, LAPACK and NumPy in the TSV. The
[adapters](../../../tools/oracles/scipy_benchmark.py) keep driver IDs separate. Two calls
linked to the same library can share the underlying numerical code.

| Problem | Driver or method | Matched result |
| --- | --- | --- |
| Cholesky at 128 and 512 | POTRF | Lower factor |
| Symmetric eigenproblem at 128 and 512 | EVR and EVD | Eigenvalues and orthonormal basis |
| Thin SVD at 128 and 512 | GESDD and GESVD | Both thin bases and singular values |
| Least squares at 50,000 × 20 | GELSY and GELSD | Full-column-rank fit |
| Five responses at order 35 | POTRS | Solve with a retained factor |
| SPD banded system at order 100,000 | PBTRF with PBTRS and PBTRS alone | New solution with fresh and retained factors |
| Shifted 50 × 50 grid | SuperLU and Jacobi-preconditioned CG (CSR and matrix-free) | Direct and iterative solutions, separately |
| Discrete Lyapunov & Sylvester equations | Bilinear transform & Bartels-Stewart | Symmetric / general solutions |
| Generalized symmetric eigenproblem, RealSchur, `nearest_psd`, `sqrt_psd` | `eigh(A, B)`, `schur`, spectral projections | Generalized eigenpairs, Schur factors, PSD projections |
| Symmetric Toeplitz & Durbin solves, CSR `spmv`/`spmm` | `solve_toeplitz`, `csr_matrix` products | Exact Toeplitz solutions and sparse matrix products |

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

The following suites reuse the [same fixtures and sample counts](../../../tools/bench/ecosystem_plan.py).
Both are part of the [0.1.0 comparison](../release-readiness.md#performance-decision).
Their native dependencies are only needed to run these benchmarks.
Both compare Cholesky, LU with a solve, symmetric eigenpairs and thin SVD at
orders 128 and 512, plus a 50,000 × 20 least-squares fit. Single-thread
runs also cover two rectangular rank-one SVDs and a spectral cutoff.
Validation uses [independent checks](../../../tools/bench/ecosystem_validation.py)
outside the timer. All inputs use the same column-major binary64 payload.

| Command | Requirements in addition to NumPy | Pairs |
| --- | --- | ---: |
| `just bench-ndarray-linalg` | System OpenBLAS development files and `pkg-config` | 12 single-thread and 9 four-thread |
| `just bench-eigen` | A C++20 GCC or Clang toolchain, Eigen, SuiteSparse CHOLMOD 5 and their `pkg-config` files | 22 single-thread Eigen, 1 single-thread CHOLMOD, and 13 four-thread Eigen (36 total) |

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
build once, then use `python3 -B tools/bench/benchmark_ecosystem.py` with
`--ndarray-linalg` or `--eigen` and `--profile` for each run. Finish a
suite before rebuilding the Rust binary with a different feature set.
The same strict comparator accepts each suite separately.

## Comparing all scheduled rivals

The four ecosystem suites share 98 workloads defined by operation,
shape, layout, fixture, ownership and requested threads. They contain
314 pairs (`206` ordinary ecosystem, `51` SciPy, `21` `ndarray-linalg`,
and `36` Eigen/CHOLMOD). Of the 98 workloads, 78 have multiple baselines
and 20 have only a SciPy reference. The largest field has seven drivers
from six libraries. For example, the single-thread symmetric eigenproblem
at order 512 includes faer, nalgebra, NumPy, SciPy EVR and EVD,
ndarray-linalg and Eigen. A win against one driver does not imply a win
against another.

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
        taskset -c 0-3 python3 -B tools/bench/benchmark_ecosystem.py --single-cpu 2 --profile "${flags[@]}" \
            > "$stem.tsv" 2> "$stem.jsonl" || rc=$?
        if (( rc != 0 && rc != 3 )); then exit "$rc"; fi
    done
done
python3 -B tools/bench/compare_benchmarks.py --all-rivals --runs 3 "$out"/*.tsv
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
python3 -B tools/bench/compare_benchmarks.py --release-0-1 --all-rivals "$out"/*.tsv
python3 -B tools/bench/compare_benchmarks.py --release-0-1 target/measurements/full-*.tsv
python3 -B tools/bench/compare_benchmarks.py --release-0-1 target/measurements/small-2-*.tsv
python3 -B tools/bench/compare_benchmarks.py --release-0-1 target/measurements/small-8-*.tsv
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
For the 209 `follow-up` pairs (out of 314 total pairs; 105 `required`),
the tool still blocks any LinearSpan
validation failure. It reports baseline errors separately. Supply all
three main and ecosystem runs and five small runs per core type.
Incomplete datasets, smoke runs and missing raw samples are rejected.

## Runtime provenance, snapshots, and cross-commit diffing

Every benchmark and oracle output records OSS-clean runtime provenance
without using `build.rs` or any extra crate dependencies (enforced by
`tools/policy/check_policy.py` and `#![forbid(unsafe_code)]`).

- **Rust CLI (`linearspan-bench`)**: `--bench-tsv`, `--bench-small-tsv`,
  `--bench-v014-tsv`, `--bench-coverage-tsv`, `--sweeps-tsv`, `--oracles`,
  and `--scipy` prepend `# key=value` provenance lines collected at runtime
  by [provenance.rs](../../../crates/linearspan-bench/src/provenance.rs).
  Run `cargo run -p linearspan-bench -- --provenance-json` to print the
  same metadata as JSON.
- **Python ecosystem driver (`tools/bench/benchmark_ecosystem.py`)**: emits
  `# key=value` provenance headers ahead of the TSV header (including
  `python_version`, `numpy_version`, `scipy_version`, and path-free
  `openblas_info`) and optionally writes `--metadata-json PATH`.
- **OSS-cleanliness guarantee**: hostnames, usernames, local absolute
  paths (`/home/...`, `/Users/...`, `C:\Users\...`, `/opt/...`),
  emails, private/loopback IPv4 addresses, MAC addresses, machine
  serials, and secrets are never collected and are rejected by both
  Rust and Python sanitizers (`tools/bench/provenance.py --check <files...>`).
- **Snapshot archiving**: use [provenance.py](../../../tools/bench/provenance.py)
  to archive verified OSS-clean TSV and oracle artifacts alongside
  `metadata.json` into
  `docs/developer/verification/snapshots/<YYYY-MM-DD>_<short-sha>_<arch>/`:

```bash
uv run --project crates/linearspan-bench python tools/bench/provenance.py \
    --snapshot target/measurements/full-1.tsv target/measurements/ecosystem-1.tsv
```

- **Cross-commit benchmark diffing**:
  [compare_benchmarks.py](../../../tools/bench/compare_benchmarks.py) tolerates
  `#` comment headers in TSVs and supports `--diff <old_tsv_or_dir> <new_tsv_or_dir>`
  for single TSV files (standard, ecosystem, or sweep schemas) or snapshot
  directories (aggregating repeated runs by median):

```bash
uv run --project crates/linearspan-bench python tools/bench/compare_benchmarks.py \
    --diff docs/developer/verification/snapshots/2026-12-20_oldsha_x86_64 \
           docs/developer/verification/snapshots/2026-12-21_newsha_x86_64
```

`--diff` checks hardware, ISA, affinity (`cpu_affinity` / `single_cpu`),
governor, and thread-budget compatibility, printing `WARNING:` notices to
`stderr` on any mismatch or dirty working tree, and reports per-kernel
speedup ratios, percentage deltas, baseline ratios, and regressions
(default threshold `1.05×`, configurable via `--regression-threshold`).

## Post-0.1.4 Wave 1 (`7602988`) Snapshot

Archived OSS-clean quiet-machine snapshot:
[summary.md](snapshots/2026-12-21_7602988a8813_x86_64/summary.md)
([metadata.json](snapshots/2026-12-21_7602988a8813_x86_64/metadata.json),
[v014.tsv](snapshots/2026-12-21_7602988a8813_x86_64/v014.tsv),
[coverage.tsv](snapshots/2026-12-21_7602988a8813_x86_64/coverage.tsv),
[sweeps.tsv](snapshots/2026-12-21_7602988a8813_x86_64/sweeps.tsv),
[scipy_ecosystem.tsv](snapshots/2026-12-21_7602988a8813_x86_64/scipy_ecosystem.tsv)).

Measured on `Intel(R) Core(TM) Ultra 9 285H` (`x86_64`, AVX2+FMA,
`RAYON_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3`
and `taskset -c 2`), comparing pre-Wave-1 (`bf7bb75c6fda`) against
post-Wave-1 (`7602988a8813`) via `tools/compare_benchmarks.py --diff`:

- **Oracles & coverage:** `tools/check_policy.py` PASS `7/7` (`311/311` live
  oracle and `311/311` benchmark coverage, `0` tracked gaps, max prod LOC
  `1507 <= 1550`); `--oracles` ALL PASS (NIST StRD `6/6`, `faer 0.23.2`
  `13/13`, API coverage `13/13`, AMD `0.2.2` `4/4`); `--scipy` ALL PASS
  (NumPy/SciPy `65/65`, Analytic `24/24`); L0/L1 `just miri` and
  `just miri-avx2` PASS on `f53e61b` (`7602988` touches only
  `#![forbid(unsafe_code)]` L2 `linearspan-dense`).
- **Aggregate `--diff` (`bf7bb75c6fda` -> `7602988a8813`):**
  - `v014.tsv`: `46` matched, `43` faster, `3` unchanged, **`0` regressions**,
    geometric mean speedup **`1.6049×`**.
  - `sweeps.tsv`: `63` matched, `57` faster, `6` unchanged, **`0` regressions**,
    `2` added (`[3b/6 numeric-only]` `refactor_into`), geometric mean speedup
    **`1.1809×`**.

| Workload | Baseline | Before (`bf7bb75`) | After (`7602988`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `RealSchur N=64` | `faer 0.23.2` | `5.203 ms` | `0.502 ms` | **`10.36×`** | `0.37×` -> **`3.42×`** |
| `RealSchur N=256` | `faer 0.23.2` | `292.22 ms` | `20.66 ms` | **`14.15×`** | `0.09×` -> **`1.20×`** |
| `trsm_lower_t_right N=128` | `faer 0.23.2` | `327.46 us` | `37.47 us` | **`8.74×`** | `0.14×` -> **`1.08×`** |
| `trsm_lower_t_right N=256` | `faer 0.23.2` | `1.570 ms` | `272.05 us` | **`5.77×`** | `0.22×` -> **`1.12×`** |
| `trsm_lower_t_right N=512` | `faer 0.23.2` | `8.407 ms` | `2.052 ms` | **`4.10×`** | `0.38×` -> **`1.32×`** |
| `trmm_lower_t_right N=512` | `faer 0.23.2` | `7.259 ms` | `2.134 ms` | **`3.40×`** | `0.46×` -> **`1.24×`** |
| `trsm_lower_left N=512` | `faer 0.23.2` | `4.215 ms` | `2.278 ms` | **`1.85×`** | `0.68×` -> **`1.09×`** |
| `trmm_lower_left N=512` | `faer 0.23.2` | `5.850 ms` | `2.232 ms` | **`2.62×`** | `0.45×` -> **`0.93×`** |
| `GenSymEig N=256` | `faer 0.23.2` | `7.272 ms` | `5.042 ms` | **`1.44×`** | `0.88×` -> **`1.12×`** |
| `SymEig nearest_psd N=256` | `faer 0.23.2` | `8.418 ms` | `3.535 ms` | **`2.38×`** | `0.72×` -> **`1.50×`** |
| `3D Poisson N=1000 solve(K=16)` | `faer 0.23.2` | `291.83 us` | `95.12 us` | **`3.07×`** | `0.75×` -> **`2.10×`** |
| `3D Poisson N=4096 solve(K=16)` | `faer 0.23.2` | `2.088 ms` | `742.06 us` | **`2.81×`** | `0.67×` -> **`1.75×`** |

- **New sparse primitives & Regime 6 (`coverage.tsv`):** 3-phase
  `refactor_into` (`[3b/6 numeric-only]`) measures `355.16 us` vs `faer`
  `592.73 us` (**`1.67×` faster**) on 3D Poisson `N=1000` (`4.764 ms` on
  `N=4096`, `1.46×` faster than one-shot `factor`); Takahashi `SelInv` 4-op
  bundle on a `12×12` 2D grid measures `66.93 us` vs `faer` single dense LLT
  inverse `119.01 us` (**`1.78×` faster**); all `25` Regime 6 coverage
  workloads pass validation.
- **SciPy ecosystem diagnostic (`scipy_ecosystem.tsv`, 1 run):** `39/51`
  wins, `0` validation failures — including `SymEig 512x512` 4T `7.60 ms`
  (**`2.28×`** vs `scipy-evr`) / `7.86 ms` (**`1.26×`** vs `scipy-evd`),
  `SymEig nearest_psd 256x256` `3.59 ms` (**`1.30×`** vs `scipy-eigh-psd`),
  and `RealSchur 64x64` `531 us` (**`1.19×`** vs `scipy-schur`; `256x256`
  `20.84 ms` = `0.82×` vs `scipy-schur`).

## Post-0.1.4 Wave 2 (`75e5e4b`) Snapshot

Archived OSS-clean quiet-machine snapshot:
[summary.md](snapshots/2026-12-25_75e5e4bcbe85_x86_64/summary.md)
([metadata.json](snapshots/2026-12-25_75e5e4bcbe85_x86_64/metadata.json),
[v014.tsv](snapshots/2026-12-25_75e5e4bcbe85_x86_64/v014.tsv),
[coverage.tsv](snapshots/2026-12-25_75e5e4bcbe85_x86_64/coverage.tsv),
[sweeps.tsv](snapshots/2026-12-25_75e5e4bcbe85_x86_64/sweeps.tsv),
[bench.tsv](snapshots/2026-12-25_75e5e4bcbe85_x86_64/bench.tsv),
[scipy_ecosystem.tsv](snapshots/2026-12-25_75e5e4bcbe85_x86_64/scipy_ecosystem.tsv)).

Measured on the same `Intel(R) Core(TM) Ultra 9 285H` host (`x86_64`, AVX2+FMA,
`RAYON_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3`
and `taskset -c 2`; kernel `Linux 7.0.0-56-generic`), diffed directly against
the Wave 1 snapshot (`7602988a8813` -> `75e5e4bcbe85`) via
`tools/compare_benchmarks.py --diff`:

- **Oracles, Miri & coverage:** `tools/check_policy.py` PASS `7/7` (`320/320`
  live oracle and `320/320` benchmark coverage, `0` tracked gaps, `6` audited
  `unsafe` files, max prod LOC `1522 <= 1550`); `just ci`, `just lint-no-simd`,
  `just miri` (`94` core + `129` blas), and `just miri-avx2` (`129/129` blas)
  ALL PASS; `--oracles` ALL PASS (NIST StRD `6/6`, `faer 0.23.2` `13/13`, API
  coverage `13/13`, AMD `0.2.2` `4/4`); `--scipy` ALL PASS (NumPy/SciPy
  **`72/72`**, Analytic `24/24`).
- **Aggregate `--diff` (`7602988a8813` -> `75e5e4bcbe85`):**
  - `v014.tsv`: `46` matched, `24` faster, `22` unchanged, **`0` regressions**,
    `6` added (TSQR / `tpqrt` / `ColPivQr` WY), geomean **`1.9315×`**.
  - `scipy_ecosystem.tsv`: `51` matched, `15` faster, `34` unchanged, `2`
    single-run 4T median variances (both still beat SciPy), geomean
    **`1.5866×`**. Diagnostic scoreboard rose from **`39/51`** to **`48/51`
    wins** (`0` validation failures).
  - `sweeps.tsv`: `65` matched, `23` faster, `36` unchanged, `6` variances
    (all `6` remain wins vs `faer` at `1.13×–1.91×`), geomean **`1.0351×`**.

| Workload | Baseline | Wave 1 (`7602988`) | Wave 2 (`75e5e4b`) | Speedup | Ratio (`base/ls`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Symmetric Toeplitz n=100/300/1000` | `scipy-toeplitz` | `55.0 / 420.7 / 4289 us` | `2.99 / 14.87 / 151.8 us` | **`18.4–28.3×`** | `0.19–0.31×` -> **`5.46–5.60×`** |
| `Durbin Toeplitz n=100/300/1000` | `scipy-toeplitz-durbin` | `48.3 / 360.2 / 3710 us` | `2.00 / 9.02 / 72.0 us` | **`24.1–51.6×`** | `0.22–0.34×` -> **`8.17–11.47×`** |
| `Grid 100x100 spmv_csr` | `scipy-spmv` | `22.55 us` | `16.47 us` | **`1.37×`** | `0.83×` -> **`1.14×`** |
| `Grid 50x50 / 100x100 spmm_csr K=16` | `scipy-spmm` | `41.8 / 175.8 us` | `16.0 / 77.4 us` | **`2.27–2.61×`** | `0.80–0.89×` -> **`1.82–2.34×`** |
| `Grid 50x50 Jacobi-CG` | `scipy-cg` | `1.040 ms` | `816.6 us` | **`1.27×`** | `2.20×` -> **`2.80×`** |
| `Grid 50x50 matrix-free CG (v014)` | `jacobi-pcg-proxy` | `2.170 ms` | `1.315 ms` | **`1.65×`** | `0.77×` -> **`1.28×`** |
| `mat_add_into / mat_axpy N=256` | `faer 0.23.2` | `41.9 / 36.4 us` | `14.9 / 13.5 us` | **`2.70–2.82×`** | `0.52–0.55×` -> **`1.33–1.46×`** |
| `mat_add_into / mat_axpy N=1024` | `faer 0.23.2` | `1.39 / 1.21 ms` | `924 / 679 us` | **`1.50–1.78×`** | `0.45–0.54×` -> **`0.72–0.77×`** |
| `compensated_dot n=4099` | `faer` uncomp dot | `2.869 us` | `0.973 us` | **`2.95×`** | `0.12×` -> **`0.34×`** |
| `GEMM N=12 / 31 / 33` | `faer 0.23.2` | `110 / 1396 / 1578 ns` | `82 / 996 / 1158 ns` | **`1.34–1.40×`** | `0.71–0.78×` -> **`0.94–1.00×`** |
| `GEMM N=63 / 65` | `faer 0.23.2` | `8.13 / 9.20 us` | `7.53 / 8.46 us` | **`1.08–1.09×`** | `0.88–0.90×` -> **`0.94–0.96×`** |
| `UnpivotedQr 100x500` | `faer 0.23.2` | `390.4 us` | `360.8 us` | **`1.08×`** | `0.95×` -> **`1.03×`** |

- **TSQR, `*tpqrt`, `ColPivQr` WY & GEMM layouts (`bench.tsv`, `v014.tsv`, `sweeps.tsv`):**
  `Unpivoted QR 50,000x20` reaches `4.317 ms` 1T (**`1.79×`** vs `faer`) and
  **`1.957 ms` 4T** (`+2.21×` positive 4T scaling over 1T, **`6.65×`** vs `faer`,
  `0`-ULP `1T == 2T == 4T`); `UnpivotedQr 100,000x32` reaches `16.33 ms` 1T
  (`1.69×`) and `10.43 ms` (`6.20 ms` min) 4T (**`4.29×`** vs `faer`);
  `merge_triangular_qr` `N=64/128` measures `34.1/167.6 us` (**`2.81×/2.20×`**
  vs `faer`); `update_triangular_qr_panel 512x64` measures `184.7 us`
  (**`1.99×`** vs `faer`); `ColPivQr apply_qt_left 2048x32x8` measures
  `79.0 us`; GEMM `N=64` wins `4/8` C/F triples and `N=256` wins **`8/8`** C/F
  triples (`1.01×–1.26×`) vs `faer`.

## Post-0.1.4 Wave 3 (`92bdfbf`) Formal Release Refresh & Snapshot

Archived OSS-clean quiet-machine formal release snapshot:
[summary.md](snapshots/2026-12-25_92bdfbf94e8b_x86_64/summary.md)
([metadata.json](snapshots/2026-12-25_92bdfbf94e8b_x86_64/metadata.json),
[v014.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/v014.tsv),
[coverage.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/coverage.tsv),
[sweeps.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/sweeps.tsv),
[wave3.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/wave3.tsv),
[bench.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/bench.tsv),
[ecosystem.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/ecosystem.tsv),
[scipy_ecosystem.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/scipy_ecosystem.tsv),
[ndarray_linalg_ecosystem.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/ndarray_linalg_ecosystem.tsv),
[eigen_ecosystem.tsv](snapshots/2026-12-25_92bdfbf94e8b_x86_64/eigen_ecosystem.tsv)).

Measured on the quiet `Intel(R) Core(TM) Ultra 9 285H` host (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`/`coverage`/
`sweeps`/`wave3`/main/4T rival runs, `taskset -c 2` for 1T rival and P-core
small runs, and `taskset -c 8` for E-core small runs):

- **Verification, Miri, oracles & packaging:**
  - `just ci`, `just lint-no-simd`, `cargo test --workspace --all-features`,
    `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`,
    and `just publish-check` (all 5 publishable crates) ALL PASS.
  - `tools/check_policy.py` PASS `7/7`: **`333/333`** live oracle coverage,
    **`333/333`** benchmark coverage, `0` tracked gaps, `9` audited `unsafe`
    files, `181` `.rs` files, max prod LOC `1522 <= 1550`, hygiene clean.
  - `just miri` (`94` core + `136` blas), `just miri-avx2` (`136/136` blas),
    and cross-arch `aarch64-unknown-linux-gnu` Miri on `linearspan-blas`
    `simd::` (`7/7` NEON tests) ALL PASS.
  - `--oracles` ALL PASS (NIST StRD `6/6`, `faer 0.23.2` `13/13`, API
    coverage `13/13`, AMD `0.2.2` `4/4`); `--scipy` ALL PASS (NumPy/SciPy
    **`80/80`**, Analytic **`25/25`**).
- **Formal 0.1.0 release checks (`runs=3` ecosystem & main, `runs=5` small):**
  - `--release-0-1 --all-rivals` (`314` pairs across `98` workloads and 4
    suites): **PASS (`exit_code=0`)** — `105` required pairs: **`89` wins,
    `16` within 1.5×, `0` over, `0` invalid**; `209` follow-up pairs:
    **`194` wins, `11` within 1.5×, `3` over** (`SymEig 256 4T` vs `numpy`
    `1.891×`, `GenSymEig 128` vs `scipy-eigh-gen` `1.512×`, `GenSymEig 256`
    vs `scipy-eigh-gen` `1.674×`), **`1` baseline invalid** (`nalgebra 0.34.2
    ThinSvd 1024x1024`, seed `345195328`). Zero LinearSpan validation failures.
    All-rivals workload win report: **`75/98`** workloads faster in every run
    against every scheduled baseline.
  - Small suite (`runs=5`, `20` required pairs vs `faer 0.23.2`): P-core
    (`CPU 2`) **`20/20` strict wins** (PASS); E-core (`CPU 8`) **`19/20`
    strict wins, `1` within 1.5×** (`Cholesky in-place 128x128` `1.215×`; PASS).
  - Main suite (`runs=3`, `177` paired workloads): **`157/177` strict wins**
    (`faer` `150/170`, `amd+strict` `1/1`, `jacobi-pcg-proxy` `2/2`,
    `penta-ldl-proxy` `4/4`, `0` validation failures; Regimes 1–4: **`121/125`**
    strict wins).

| Rival stack | Version | Strict wins (`runs=3`) | Tied / slower | Baseline invalid |
| --- | --- | ---: | ---: | ---: |
| `faer` | `0.23.2` | `62 / 71` | `9` | `0` |
| `ndarray` | `0.17.2` | `16 / 17` | `1` | `0` |
| `nalgebra` | `0.34.2` | `46 / 48` | `1` | `1` |
| `numpy` | `2.5.5` + OpenBLAS `0.3.34` | `61 / 70` | `9` | `0` |
| SciPy drivers | `1.18.1` + OpenBLAS `0.3.31.dev` | `46 / 51` | `5` | `0` |
| `ndarray-linalg` | `0.18.1` + OpenBLAS `0.3.32` | `21 / 21` | `0` | `0` |
| `eigen` | `3.4.0` + OpenMP | `31 / 35` | `4` | `0` |
| `cholmod` | `5.3.4` + Eigen `3.4.0` | `0 / 1` | `1` | `0` |
| **Total** | **8 stacks** | **`283 / 314`** | **`30`** | **`1`** |

- **Wave 2 (`75e5e4b`) -> Wave 3 (`92bdfbf`) highlights & `wave3.tsv`:**

| Workload | Suite / Baseline | Before / Baseline | Wave 3 (`92bdfbf`) | Gain / Ratio |
| --- | --- | ---: | ---: | ---: |
| `Cholesky solve_refined_into N=128` | `v014` (Wave 2 -> Wave 3) | `293.5 us` | `29.26 us` | **`10.03×`** speedup |
| `Cholesky solve_refined_into N=512` | `v014` (Wave 2 -> Wave 3) | `4.322 ms` | `342.7 us` | **`12.61×`** speedup |
| `3D Poisson 16^3 (N=4096) [3/6 factor]` | `sweeps` / `faer` | `6.899 ms` | `4.889 ms` | **`1.41×`** (`1.15×` vs `faer`) |
| `3D Poisson 16^3 (N=4096) [3b/6 numeric]` | `sweeps` / `faer` | `4.740 ms` | `3.265 ms` | **`1.45×`** (`1.07×` vs `faer`) |
| `3D Poisson 16^3 (N=4096) [5/6 solve(16)]` | `sweeps` / `faer` | `854.1 us` | `741.7 us` | **`1.15×`** (`1.50×` vs `faer`) |
| `3D Poisson 24^3 (N=13824) SparseChol+solve` | `wave3` / `faer` `37.47 ms` | `105.4 ms` pre-SN | `41.68 ms` | **`2.53×`** (`0.90×` vs `faer`) |
| `Cholesky N=512 / 1024 / 2048 (4T)` | `wave3` / `faer 0.23.2` | `0.69 / 3.61 / 34.0 ms` | `0.41 / 2.81 / 16.7 ms` | **`1.67× / 1.28× / 2.04×`** vs `faer` |
| `LU N=512 / 1024 / 2048 (4T)` | `wave3` / `faer 0.23.2` | `2.87 / 13.1 / 63.2 ms` | `0.61 / 3.98 / 33.5 ms` | **`4.68× / 3.30× / 1.89×`** vs `faer` |
| `ThinSvd vals-only 1T N=256..2048` | `wave3` / `faer` vals / full | `5.1..2032 ms` (vals) | `3.22..654.4 ms` | **`1.39–3.11×`** vals / **`2.49–4.80×`** full |
| `ThinSvd vals-only 4T N=256..2048` | `wave3` / `faer` vals / full | `5.6..638.3 ms` (vals) | `3.41..543.7 ms` | **`1.13–1.65×`** vals / **`1.72–2.26×`** full |
| `SymEig vals-only 1T N=1024 / 2048` | `wave3` / `faer` vals / full | `58.5 / 460.1 ms` (vals) | `56.6 / 348.7 ms` | **`1.03–1.32×`** vals / **`2.32–2.98×`** full |
| `gemmt_lower_frame N=128 / 256 / 512` | `wave3` / `faer` full GEMM | `54.7 / 445 / 3643 us` | `35.6 / 294 / 2244 us` | **`1.54× / 1.52× / 1.62×`** vs full GEMM |

- **SIMD portability & MSRV scope (`#24`):** Generalized BLIS `(MR, NR)`
  packing, a complete `aarch64` NEON L1/L2/L3 backend (verified under
  cross-arch Miri), and AVX2 BLAS-1 + `4×4` tile-transpose SIMD landed under
  MSRV `1.88`. `x86_64` AVX-512 microkernels remain deferred pending a future
  workspace MSRV `1.89+` bump (AVX-512 intrinsics stabilized in Rust 1.89).

## Post-0.1.4 Wave 4 (`928a7ff`) Formal Release Refresh & Snapshot

Archived OSS-clean quiet-machine formal release snapshot:
[summary.md](snapshots/2026-12-25_928a7ff1b6cd_x86_64/summary.md)
([metadata.json](snapshots/2026-12-25_928a7ff1b6cd_x86_64/metadata.json),
[v014.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/v014.tsv),
[coverage.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/coverage.tsv),
[sweeps.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/sweeps.tsv),
[wave3.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/wave3.tsv),
[wave4.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/wave4.tsv),
[bench.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/bench.tsv),
[ecosystem.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/ecosystem.tsv),
[scipy_ecosystem.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/scipy_ecosystem.tsv),
[ndarray_linalg_ecosystem.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/ndarray_linalg_ecosystem.tsv),
[eigen_ecosystem.tsv](snapshots/2026-12-25_928a7ff1b6cd_x86_64/eigen_ecosystem.tsv)).

Measured on the quiet `Intel(R) Core(TM) Ultra 9 285H` host (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`/`coverage`/
`wave3`/`wave4`/main/4T rival runs, `taskset -c 2` for `sweeps`/1T rival/
P-core small runs, and `taskset -c 8` for E-core small runs):

- **Verification, Miri, oracles & packaging:**
  - `just ci`, `just lint-no-simd`, `cargo test --workspace --all-features`,
    `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`,
    and `just publish-check` (all 5 publishable crates) ALL PASS.
  - `tools/check_policy.py` PASS `7/7`: **`347/347`** live oracle coverage,
    **`347/347`** benchmark coverage, `0` tracked gaps, `9` audited `unsafe`
    files, `190` `.rs` files, max prod LOC `1522 <= 1550`, hygiene clean.
  - Miri strict-provenance (verified on `21831848`; zero L0/L1 changes since):
    `just miri` (`94` core + `zero_alloc_arena` + `137` blas), `just miri-avx2`
    (`137/137` blas), and cross-arch `aarch64-unknown-linux-gnu` Miri
    (`gemm_rounds_at_the_same_depth_with_packed_and_direct_inputs` + `simd::`
    `7/7` + `blas3::gemmt::` `3/3`) ALL PASS.
  - `--oracles` ALL PASS (NIST StRD `6/6`, `faer 0.23.2` `13/13`, API
    coverage `14/14`, AMD `0.2.2` `4/4`); `--scipy` ALL PASS (NumPy/SciPy
    **`91/91`**, Analytic **`25/25`**).
- **Formal 0.1.0 release checks (`runs=3` ecosystem & main, `runs=5` small):**
  - `--release-0-1 --all-rivals` (`314` pairs across `98` workloads and 4
    suites): **PASS (`exit_code=0`)** — `105` required pairs: **`93` wins,
    `12` within 1.5×, `0` over, `0` invalid**; `209` follow-up pairs:
    **`196` wins, `12` within 1.5×, `0` over, `1` baseline invalid**
    (`nalgebra 0.34.2 ThinSvd 1024x1024`, seed `345195328`). All three former
    `>1.5×` follow-up gaps from Wave 3 are cleared (`SymEig 256 4T` vs `numpy`
    `1.891× -> 0.994×` **WIN**; `GenSymEig 128` vs `scipy-eigh-gen`
    `1.512× -> 1.003×` and vs `eigen` `1.355× -> 0.892×` **WIN**;
    `GenSymEig 256` vs `scipy-eigh-gen` `1.674× -> 1.001×` and vs `eigen`
    `1.051× -> 0.632×` **WIN**). Zero LinearSpan validation failures;
    **`78/98`** all-rivals workload wins.
  - Small suite (`runs=5`, `20` required pairs vs `faer 0.23.2`): P-core
    (`CPU 2`) **`20/20` strict wins** (PASS); E-core (`CPU 8`) **`19/20`
    strict wins, `1` within 1.5×** (PASS).
  - Main suite (`runs=3`, `177` paired workloads): **`157/177` strict wins**,
    `11` within 1.5×, `9` over (all in asymmetric Regime 5 baselines), `0`
    invalid (Regimes 1–4: **`120/125`** strict wins, `5` within 1.5×, `0` over).

| Rival stack | Version | Strict wins (`runs=3`) | Within 1.5× | Over 1.5× | Baseline invalid |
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

- **Wave 3 (`92bdfbf`) -> Wave 4 (`928a7ff`) `--diff` & `wave4.tsv` highlights:**

| Workload | Suite / Baseline | Wave 3 / Baseline | Wave 4 (`928a7ff`) | Gain / Ratio |
| --- | --- | ---: | ---: | ---: |
| `SymEig vals-only N=512 / 1024 / 2048 (4T)` | `wave3` / `faer` vals | `13.3 / 59.1 / 354.6 ms` | `8.03 / 36.8 / 170.0 ms` | **`1.61–2.09×`** (`1.21–1.36×` vs `faer` vals) |
| `ColPivQr apply_qt_left 2048x32x8` | `v014` / `faer 0.23.2` | `85.92 us` | `46.39 us` | **`1.85×`** (`0.60× -> 1.07×` vs `faer`) |
| `GenSymEig N=128 / 256` | `v014` / `faer 0.23.2` | `1.035 / 5.189 ms` | `885.2 us / 4.129 ms` | **`1.17–1.26×`** (`1.45× / 1.38×` vs `faer`) |
| `gemmt_upper N=256` | `wave3` / `faer_tri` | `333.2 us` | `259.1 us` | **`1.29×`** (`0.71× -> 0.93×`; `1.74×` vs full `N=512`) |
| `3D Poisson 16^3 [3/6 factor / 3b/6 numeric]` | `sweeps` / `faer 0.23.2` | `4.89 / 3.27 ms` | `4.49 / 2.75 ms` | **`1.09× / 1.19×`** (`1.25× / 1.26×` vs `faer`) |
| `3D Poisson 24^3 (N=13824) SparseChol+solve` | `wave3` / `faer 0.23.2` | `41.68 ms` | `37.87 ms` | **`1.10×`** (`0.90× -> 1.01×` vs `faer`) |
| `LowRankWoodbury factor+solve N=2000/5000` | `wave4` / dense `faer` LLT | `45.6 / 723.0 ms` | `193.6 us / 1.16 ms` | **`235.6× / 623.3×`** vs dense LLT |
| `LowRankWoodbury factor(D+UMU') / 16x solve` | `wave4` / direct `faer` | `378 / 173 us` (`N=2000`) | `179 / 145 us` | **`2.11× / 1.20×`** (`1.38× / 1.49×` at `N=5000`) |
| `WOrthProj build+project m=2000 / 5000` | `wave4` / dense `[E,X]` QR | `1.88 / 13.18 ms` | `260.7 / 831.0 us` | **`7.20× / 15.86×`** vs dense `[E,X]` QR |

## Post-0.1.4 Wave 5 (`1cc6e24`) Formal Release Refresh & Snapshot

Archived OSS-clean quiet-machine formal release snapshot:
[summary.md](snapshots/2026-12-25_1cc6e244c556_x86_64/summary.md)
([metadata.json](snapshots/2026-12-25_1cc6e244c556_x86_64/metadata.json),
[v014.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/v014.tsv),
[coverage.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/coverage.tsv),
[sweeps.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/sweeps.tsv),
[wave3.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/wave3.tsv),
[wave4.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/wave4.tsv),
[bench.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/bench.tsv),
[ecosystem.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/ecosystem.tsv),
[scipy_ecosystem.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/scipy_ecosystem.tsv),
[ndarray_linalg_ecosystem.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/ndarray_linalg_ecosystem.tsv),
[eigen_ecosystem.tsv](snapshots/2026-12-25_1cc6e244c556_x86_64/eigen_ecosystem.tsv)).

Measured on the quiet `Intel(R) Core(TM) Ultra 9 285H` host (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`/`coverage`/
`wave3`/`wave4`/main/4T rival runs, `taskset -c 2` for `sweeps`/1T rival/
P-core small runs, and `taskset -c 8` for E-core small runs):

- **Verification, Miri, oracles & packaging:**
  - `just ci`, `just lint-no-simd`, `cargo test --workspace --all-features`,
    `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`,
    and `just publish-check` (all 5 publishable crates) ALL PASS.
  - `tools/check_policy.py` PASS `7/7`: **`347/347`** live oracle coverage,
    **`347/347`** benchmark coverage, `0` tracked gaps, `9` audited `unsafe`
    files, `196` `.rs` files, max prod LOC `1546 <= 1550`, hygiene clean.
  - Miri strict-provenance (verified on `edf9e322` / `797b0eae`; zero L0/L1
    edits since): `just miri`, `just miri-avx2` (`137/137` blas +
    `zero_alloc_blas`), and cross-arch `aarch64-unknown-linux-gnu` Miri
    (`gemm_rounds_at_the_same_depth_with_packed_and_direct_inputs` + `simd::`
    `7/7` + `blas3::gemmt::` `3/3`) ALL PASS.
  - `--oracles` ALL PASS (NIST StRD `6/6`, `faer 0.23.2` `13/13`, API
    coverage `14/14`, AMD `0.2.2` `4/4`); `--scipy` ALL PASS (NumPy/SciPy
    **`91/91`**, Analytic **`25/25`**).
- **Formal 0.1.0 release checks (`runs=3` ecosystem & main, `runs=5` small):**
  - `--release-0-1 --all-rivals` (`314` pairs across `98` workloads and 4
    suites): **PASS (`exit_code=0`)** — `105` required pairs: **`91` wins,
    `14` within 1.5×, `0` over, `0` invalid**; `209` follow-up pairs:
    **`206` wins, `2` within 1.5×** (`Grid 50x50 direct SPD` vs `eigen`
    `1.199×` and `cholmod` `1.104×`), **`0` over, `1` baseline invalid**
    (`nalgebra 0.34.2 ThinSvd 1024x1024`, seed `345195328`). Clean sweeps
    against **SciPy (`51/51`)** and **`ndarray-linalg` (`21/21`)**, **`34/35`**
    against C++20 Eigen, **`297/314`** strict wins across all 8 stacks,
    **`85/98`** all-rivals workload wins, and `0` LinearSpan validation
    failures.
  - Small suite (`runs=5`, `20` required pairs vs `faer 0.23.2`): P-core
    (`CPU 2`) **`20/20` strict wins** (PASS); E-core (`CPU 8`) **`19/20`
    strict wins, `1` within 1.5×** (PASS).
  - Main suite (`runs=3`, `177` paired workloads): **`161/177` strict wins**,
    `7` within 1.5×, `9` over (all in asymmetric Regime 5 baselines), `0`
    invalid (Regimes 1–4: **`123/125`** strict wins, `2` within 1.5×, `0` over).

| Rival stack | Version | Strict wins (`runs=3`) | Within 1.5× | Over 1.5× | Baseline invalid |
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

- **Wave 4 (`928a7ff`) -> Wave 5 (`1cc6e24`) `--diff` highlights (all 8 suites positive geomean):**

| Workload | Suite / Baseline | Wave 4 (`928a7ff`) | Wave 5 (`1cc6e24`) | Gain / Ratio |
| --- | --- | ---: | ---: | ---: |
| `RealSchur 256` | `scipy-schur` | `20.43 ms` | `14.68 ms` | **`1.39×`** (`0.83× -> 1.16×` vs SciPy; `1.86×` vs `faer`) |
| `RealSchur 64` | `eigen` | `537.8 us` | `380.2 us` | **`1.41×`** (`0.94× -> 1.35×` vs Eigen; `1.70×` vs SciPy) |
| `SymEig 512 (4T)` | `scipy-evd` | `11.29 ms` | `6.32 ms` | **`1.79×`** (`0.87× -> 1.56×` vs SciPy; `2.36×` vs `faer`) |
| `SymEig 128 / 256 / 1024 (4T)` | `numpy` | `0.70 / 2.08 / 46.5 ms` | `0.57 / 1.51 / 41.1 ms` | **`1.13–1.38×`** (`1.10× / 1.62× / 1.44×` vs NumPy) |
| `GenSymEig 128 / 256` | `scipy-eigh-gen` | `891 / 4103 us` | `767 / 3526 us` | **`1.16×`** (`1.17× / 1.19×` vs SciPy; `1.68× / 1.61×` vs `faer`) |
| `SymEig vals-only 512 (1T / 4T)` | `wave3` / `faer` vals | `11.24 / 8.03 ms` | `6.13 / 4.03 ms` | **`1.83× / 1.99×`** (`1.79× / 2.71×` vs `faer` vals) |
| `WOrthProj project_mat_into 2k / 5k` | `wave4` / `faer` | `168.5 / 455.7 us` | `55.9 / 159.5 us` | **`3.02× / 2.86×`** (`1.77× / 1.77×` vs `faer`; `29.8×` vs `[E,X]`) |
| `Woodbury solve_mat_into 2k / 5k` | `wave4` / `faer` | `136.9 / 688.6 us` | `70.1 / 342.2 us` | **`1.95× / 2.01×`** (`1.04× / 1.33×` vs `faer`; `854×` vs LLT) |
| `GEMM N=12` / `trmm_lower_left N=128` | `sweeps` / `v014` | `94.6 ns` / `40.3 us` | `62.0 ns` / `36.2 us` | **`1.53×`** (`1.22×` vs `faer`) / **`1.11×`** (`1.03×` vs `faer`) |
| `gemmt_lower_frame N=256 / 512` | `wave3` / full `faer` | `262 / 2083 us` | `250 / 1972 us` | **`1.05× / 1.06×`** (`1.79× / 1.88×` vs full; `0.97–0.99×` vs `faer_tri`) |

## Post-0.1.4 Wave 6 (`2e254fc`) Formal Release Refresh & Snapshot

Archived OSS-clean quiet-machine formal release snapshot:
[summary.md](snapshots/2026-12-26_2e254fca682f_x86_64/summary.md)
([metadata.json](snapshots/2026-12-26_2e254fca682f_x86_64/metadata.json),
[v014.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/v014.tsv),
[coverage.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/coverage.tsv),
[sweeps.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/sweeps.tsv),
[wave3.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/wave3.tsv),
[wave4.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/wave4.tsv),
[pipelines.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/pipelines.tsv),
[bench.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/bench.tsv),
[ecosystem.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/ecosystem.tsv),
[scipy_ecosystem.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/scipy_ecosystem.tsv),
[ndarray_linalg_ecosystem.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/ndarray_linalg_ecosystem.tsv),
[eigen_ecosystem.tsv](snapshots/2026-12-26_2e254fca682f_x86_64/eigen_ecosystem.tsv)).

Measured on the quiet `Intel(R) Core(TM) Ultra 9 285H` host (`x86_64`,
AVX2+FMA, `Linux 7.0.0-56-generic`, `RAYON_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=1`, pinned via `taskset -c 0-3` for `v014`/`coverage`/
`wave3`/`wave4`/`pipelines`/main/4T rival runs, `taskset -c 2` for `sweeps`/
1T rival/P-core small runs, and `taskset -c 8` for E-core small runs):

- **Verification, Miri, oracles & packaging:**
  - `just ci`, `just lint-no-simd`, `cargo test --workspace --all-features`,
    `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`,
    and `just publish-check` (all 5 publishable crates) ALL PASS.
  - `tools/check_policy.py` PASS `7/7`: **`347/347`** live oracle coverage,
    **`347/347`** benchmark coverage, `0` tracked gaps, `9` audited `unsafe`
    files, `201` `.rs` files, max prod LOC `1546 <= 1550`, hygiene clean across
    `353` files.
  - Miri strict-provenance (re-verified on `2e254fc` after adding the L0 TLS
    workspace pool): `just miri` (`core`, `zero_alloc_arena`, `blas` `137/137`),
    `linearspan-core --test tls_workspace_pool`, `just miri-avx2` (`137/137`
    blas + `zero_alloc_blas`), and cross-arch `aarch64-unknown-linux-gnu` Miri
    (verified on `edf9e322`; zero `linearspan-blas` edits since) ALL PASS.
  - `--oracles` ALL PASS (NIST StRD `6/6`, `faer 0.23.2` `13/13`, API
    coverage `14/14`, AMD `0.2.2` `4/4`); `--scipy` ALL PASS (NumPy/SciPy
    **`91/91`**, Analytic **`25/25`**).
- **Formal 0.1.0 release checks (`runs=3` ecosystem & main, `runs=5` small):**
  - `--release-0-1 --all-rivals` (`314` pairs across `98` workloads and 4
    suites): **PASS (`exit_code=0`)** — `105` required pairs: **`92` wins (+1),
    `13` within 1.5×, `0` over, `0` invalid**; `209` follow-up pairs:
    **`207` wins (+1), `1` within 1.5×** (`Cholesky 512x512 4T` vs
    `scipy-potrf` `1.160×`), **`0` over, `1` baseline invalid**
    (`nalgebra 0.34.2 ThinSvd 1024x1024`, seed `345195328`). Clean sweeps
    against **Eigen (`35/35`, up from `34/35`)**, **CHOLMOD (`1/1`, up from
    `0/1`)**, and **`ndarray-linalg` (`21/21`)**, **`66/70`** against NumPy
    (+2), **`50/51`** against SciPy, **`299/314`** strict wins across all 8
    stacks, **`85/98`** all-rivals workload wins, and `0` LinearSpan
    validation failures.
  - Small suite (`runs=5`, `20` required pairs vs `faer 0.23.2`): P-core
    (`CPU 2`) **`20/20` strict wins** (PASS); E-core (`CPU 8`) **`19/20`
    strict wins, `1` within 1.5×** (PASS).
  - Main suite (`runs=3`, `177` paired workloads): **`161/177` strict wins**,
    `8` within 1.5×, `8` over (all in asymmetric Regime 5 baselines), `0`
    invalid (Regimes 1–4: **`123/125`** strict wins, `2` within 1.5×, `0` over).

| Rival stack | Version | Strict wins (`runs=3`) | Within 1.5× | Over 1.5× | Baseline invalid |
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

- **Wave 5 (`1cc6e24`) -> Wave 6 (`2e254fc`) `--diff` & `wave4.tsv` (`22/22` beat `faer`) highlights:**

| Workload | Suite / Baseline | Wave 5 (`1cc6e24`) | Wave 6 (`2e254fc`) | Gain / Ratio |
| --- | --- | ---: | ---: | ---: |
| `Grid 50x50 direct SPD (owned)` | `eigen` / `cholmod` | `1,078 / 1,070 us` | `649 / 647 us` | **`1.66× / 1.65×`** (`1.41×` vs Eigen `35/35`; `1.50×` vs CHOLMOD `1/1`; `3.57×` vs SciPy) |
| `3D Poisson n=10 (N=1000) numeric / factor` | `sweeps` / `faer` | `352.2 / 774.3 us` | `202.4 / 549.3 us` | **`1.74× / 1.41×`** (`2.99× / 2.01×` vs `faer`; `1.34×` full solve) |
| `3D Poisson n=16 (N=4096) order / factor` | `sweeps` / `amd` & `faer` | `1.010 / 4.521 ms` | `0.932 / 4.406 ms` | **`1.08× / 1.03×`** (`1.68×` vs `amd`; `1.29×` vs `faer`) |
| `Woodbury factor(D+aB'B) N=5000 r=64 (4T)` | `wave4` / `faer` | `1,657.7 us` | `353.3 us` | **`4.69×`** (`0.45× -> 2.13×` vs `faer`) |
| `Woodbury factor(D+UMU') N=2000 / 5000 (4T)` | `wave4` / `faer` | `218.8 / 1,297 us` | `78.8 / 599.8 us` | **`2.78× / 2.16×`** (`2.16× / 1.68×` vs `faer`; **`22/22`** `wave4` wins) |
| `LU factor+solve 256x256 (4T)` | `ecosystem` / `faer` & `numpy` | `334.2 / 290.8 us` | `201.2 / 255.7 us` | **`1.66× / 1.14×`** (`3.78×` vs `faer`; `1.0005×` run-1 vs NumPy) |
| `LU factor+solve 512x512 (4T)` | `eigen` / `faer` | `793.8 / 791.4 us` | `639.7 / 693.9 us` | **`1.24× / 1.14×`** (`4.94×` vs Eigen; `4.91×` vs `faer`) |
| `LU factor+solve 1024x1024 (4T)` | `wave3` / `numpy` | `4.628 / 4.406 ms` | `3.827 / 3.932 ms` | **`1.21× / 1.12×`** (`3.54×` vs `faer`; `1.30×` vs NumPy) |
| `LU factor+solve 1024x1024 (1T)` | `ecosystem` / `numpy` | `12.98 ms` | `12.95 ms` | flipped `1.016× -> 0.976×` **3-run WIN** (`1.03×` run-1) |

- **Multi-operator composition suite (`--bench-pipelines-tsv`, Regime 9) & memory telemetry:**
  - `iter_gram_chol_solve 20x (10kx32)`: `5.931 ms` = **`1.52×`** vs `faer 0.23.2` (`1.20×` vs owned per-iteration allocation).
  - `woodbury_projector_loop 10x (4k, r=32, B=100, k=10)`: `325.9 us` = **`2.45×`** vs `faer 0.23.2` (`1.04×` vs owned).
  - `outer_4t_mixed_solvers (4Tx10)`: `5.689 ms` = **`1.47×`** vs `faer 0.23.2` (`1.32×` vs owned; **`3.60×`** parallel scaling vs 1T serial).
  - Process RSS / `VmHWM` under shared `<= 16 MiB` TLS `Workspace` pooling
    (`linearspan-core::arena::tls`, worst-case per-thread cap reduced
    `128 MiB -> 40 MiB`): `peak_rss_kib = 32,628 KiB` (`31.9 MiB`),
    `vm_hwm_4t_burst_delta_kib = 1,968 KiB` (`1.92 MiB`),
    `vm_hwm_total_delta_kib = 4,500 KiB` (`4.39 MiB`).

## 0.1.6 AVX-512 & new suite measurements on 2026-12-28

The [`2e254fc`](snapshots/2026-12-26_2e254fca682f_x86_64/summary.md) pinned
Linux 8-stack archive above remains the latest full multi-driver (`Eigen` /
`CHOLMOD` / `ndarray-linalg` / `NumPy` / `SciPy` `runs=3`) snapshot because
the `0.1.6` verification host below runs Windows without `taskset` or system
`Eigen`/`CHOLMOD`/`OpenBLAS` libraries. The measurements below record the
new `v0.1.6` crates, AVX-512 microkernels, and Waves 7–8.1 suites on a
separate quiet AVX-512 host (`AMD Ryzen 7 7800X3D`, Zen 4, Windows `x86_64`,
runtime-dispatched `avx512f+dq+vl+fma` without `-C target-cpu=native`, Rust
`1.100.1`, `RAYON_NUM_THREADS=4`, host CPU load `2.6%–10.7%` `< 15%` via
Win32 `GetSystemTimes` 3-second averages across Waves 8 / 8.1; code tree
verified at `9da817d`, followed by `#54` `06e1f8c`, `#55` `58d9449`, and
release metadata `c3349ab`):

- **Verification, oracles, Miri, `.text` & packaging (`v0.1.6`):**
  - `tools/policy/check_policy.py` **PASS (`7/7`)**: **`454/454`** live
    oracle coverage, **`454/454`** benchmark coverage, `0` gaps, `23` audited
    `unsafe` files, `266` `.rs` files, max prod LOC `1548 <= 1550`, hygiene
    clean across `446` files.
  - GitHub Actions CI (`f9ea37f`, Run `52216450692`): **3/3 PASS** (`verify`
    x86-64, `verify-aarch64`, and `miri`).
  - Live oracles: `--oracles` ALL PASS (`NIST StRD 6/6`, `faer 0.23.2 13/13`,
    `API coverage 18/18`, `AMD 0.2.2 4/4`); `--scipy` ALL PASS (`NumPy 2.5.5`
    / `SciPy 1.18.1` **`92/92`**, `Analytic 25/25`, Wave 4 `15` Fraction RNE,
    `scipy.fft <= 2.06e-15`, VML 110-digit Python `Decimal`: `exp 0.7302`,
    `expm1 0.5485`, `ln 0.5000`, `log1p 0.5053`, `sqrt 0.0000`,
    **`pow_f64 0.5297`**, **`pow_f32 0.5272`** ULP, with bitwise `0`-ULP
    `pow_scalar` parity); `linearspan-vml --release --test exhaustive_f32`
    PASS across all `4,294,967,296` `f32` bit patterns plus `pow_f32` edge
    sweeps.
  - Strict-provenance Miri (`-Zmiri-strict-provenance`): **`0` UB** across
    `linearspan-core` (`45/45` + `exact` `23/23`), `linearspan-vml`
    (`x64`/`avx2`/`avx512` `30/30`, `0` shims), `linearspan-fft`
    (`x64`/`avx2`/`avx512`, `0` shims), and `linearspan-blas` (`x64`/`avx2`
    + `avx512` non-`cvtps2pd` suites, `0` new shims).
  - `.text` symbol-size audit (`tools/policy/check_text_sizes.py --binary target/release/linearspan-bench.exe --max-kib 64 --strict`):
    **exit `0`**, **`0 / 8,698`** non-bench `linearspan*` symbols `> 64 KiB`
    (max `49.44 KiB`, down from `99.8 KiB` pre-`#53`).
  - Packaging (`just publish-check`): **7/7** `0.1.6` `.crate` archives
    verified (`linearspan-core`, `linearspan-vml`, `linearspan-blas`,
    `linearspan-fft`, `linearspan-dense`, `linearspan-sparse`, `linearspan`).

### New `v0.1.6` benchmark suites (`598/598` + `348/348` validations PASS)

| Suite / Workload | Baseline | LinearSpan `v0.1.6` | Baseline time | Ratio (`ref / ls`) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `FFT 1D pow2 n=65536` (`--bench-fft-tsv`) | scalar Stockham ref | — | — | **`4.22×`** | `2.20×` vs Pre-W7; `22/22` FFT/RFFT/DCT wins (`batch 1024×64` `1.94×`, `4096×32` `1.87×`, `DCT-II 4096` `5.84×`) |
| `VML pow_f64_into n=100k` (`--bench-vml-tsv`) | `std::f64::powf` | `236.6 µs` | `935.9 µs` | **`3.96×`** | `3.66×–3.96×` across `n=16..100k`; `168/168` VML wins vs `std-libm` |
| `VML pow_scalar_f64_into n=100k` | `std::f64::powf` | `227.9 µs` | `967.3 µs` | **`4.25×`** | `3.84×–4.25×` across `n=16..100k`; `0`-ULP parity with `pow_f64_into` |
| `VML pow_f32_into n=100k` | `std::f32::powf` | `110.5 µs` | `459.7 µs` | **`4.16×`** | `2.75×–4.28×` across `n=16..100k` (`ln_f64` `4.00×`, `log1p_f64` `4.12×`, `sqrt_f32` `9.55×`) |
| `VML pow_scalar_f32_into n=100k` | `std::f32::powf` | `105.5 µs` | `500.4 µs` | **`4.74×`** | `3.21×–4.74×` across `n=16..100k`; `0`-ULP parity with `pow_f32_into` |
| `ValidatedMatRef::gemv_into ×100 (256×256 Col / Row)` | `blas::gemv_into` | `437.8 / 417.9 µs` | `714.1 / 528.4 µs` | **`1.63× / 1.26×`** | `--bench-validated-tsv` (`8/8` pass, `0`-ULP bitwise parity) |
| `ValidatedMatRef::gemv_into ×100 (2048×512 Col / Row)` | `blas::gemv_into` | `8.77 / 8.12 ms` | `15.30 / 15.11 ms` | **`1.74× / 1.86×`** | Eliminates redundant $O(mn)$ finiteness scan |
| `ValidatedMatRef::gemv_into ×100 (50000×20 Col / Row)` | `blas::gemv_into` | `8.15 / 7.61 ms` | `14.37 / 13.92 ms` | **`1.76× / 1.83×`** | `gram_xtwx_into 50000×20` Col `1.14×` / Row `1.06×` |
| `Regime 10 cold-iCache 5-kernel loop (16 steps)` | `faer 0.23 + std` | `217.05 µs` | `~295 µs` | **`1.36×`** | `--bench-icache-tsv`: `SmallQr` -> `Projector` -> `Cholesky` -> `trsm` -> `vml`, `~37 KiB` data vs `> 160 KiB` `.text` |

### Selected Wave 7 + Wave 8.1 AVX-512 kernel highlights (`AMD Ryzen 7 7800X3D`)

| Workload | Baseline | LinearSpan `v0.1.6` | Ratio / Speedup |
| --- | --- | ---: | --- |
| `transpose_tile_col_to_row f64 8×8 / 16×8 / 64×64` (`#47`) | scalar tile ref | `40.5 / 50.4 / 632.7 ns` | **`1.88× / 2.81× / 7.55×`** (`row_to_col_widen 64×64` `510.5 ns` = `8.80×`) |
| `dd_add_lanes_in_place n=4096` (`--bench-wave4-tsv`) | scalar EFT loop | `2.50 µs` | **`1.43×`** vs ref (`1.47×` vs W8 via L1d-zipped backward ZMM scan) |
| `GEMM 512×512 4T` / `(4096×32)*(32×32)` | `faer 0.23` / Pre-W7 | — | `3.21×` vs Pre-W7 (W7.0 peak `4.04×` / `0.98×` vs `faer`); tall `2.51×` |
| `trsm_lower_left N=512` / `trsm_lower_t_right 128..512` | `faer 0.23` | — | **`1.29×`** / **`1.01×–1.11×`** vs `faer` |
| `EquilibratedCholesky N=128 / 512` | Pre-W7 / `faer 0.23` | — | **`7.82× / 3.17×`** vs Pre-W7 (`1.46×` vs `faer`) |
| `Cholesky::solve_refined_into N=128 / 512` | Pre-W7 | — | **`3.54× / 2.47×`** via $O(n)$ AM-GM 1-step cert + 2-stream SLP EFT |
| `UnpivotedQr 100k×32 4T` | `faer 0.23` | `6.94 ms` | **`2.93×`** vs `faer` (`2.16×` vs Pre-W7) |
| `Discrete Sylvester N=32 / 64` | Pre-W7 / `faer 0.23` | — | **`2.55× / 2.82×`** vs Pre-W7 (`1.01×` vs `faer`) |
| `3D Poisson n=10 / 16 solve(K=16)` (`--sweeps-tsv`) | `faer 0.23` | `137.05 µs / 1.12 ms` | **`1.77× / 1.54×`** vs `faer` (`1.16×–1.21×` vs W8 after inline panel copy) |

- **Caveats & follow-up:**
  - These `0.1.6` timings come from single-run quiet-host Windows AVX-512
    verification rather than a pinned `runs=3` Linux 8-stack campaign; refresh
    the archived Linux `snapshots/` bundle next time all 8 rival stacks are
    benchmarked together on Linux.
  - On `AMD Ryzen 7 7800X3D`, `SymEig nearest_psd/sqrt_psd N=64` stays faster
    than `faer 0.23` (`285.5 / 293.7 µs`, `1.05× / 1.09×` vs `faer`) but sits
    below Wave 7.1 (`1.40× / 1.44×`; `SymEig N >= 128` is `0.99×–1.01×`),
    tracked in [roadmap.md](../roadmap.md#v015-wave-6-formal-verification-and-post-015-focus)
    for follow-up outside `qr_iter.rs`.

## Post-0.1.6 Wave 4 measurements on 2026-12-31 (Issues #56, #57, #58)

Measured on the quiet Windows `x86_64` AVX-512 host (`16` logical CPUs, Zen 4
runtime-dispatched `avx512f+dq+bw+vl+cd+fma` without `-C target-cpu=native`,
base commit `cbde958e8532` Wave 4 working tree, crate `0.1.6`, `rustc 1.100.1
(20ddd0171 2026-11-25)`, MSRV `1.89` verified via `cargo +1.89`,
`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`, host CPU load `3.82%–6.76%`
pre-bench and `1.78%–4.34%` post-bench, all `< 15%`):

- **Static, policy, supply chain, docs & MSRV 1.89:**
  - `cargo fmt --all -- --check`, `cargo clippy -D warnings` (workspace,
    `linearspan-bench`, pure-safe `--no-default-features --features
    dense,sparse,fft,vml`, and `linearspan --all-features`), `cargo deny check
    advisories bans sources licenses`, `RUSTDOCFLAGS="-D warnings" cargo doc`
    (workspace and `linearspan --all-features`), and `cargo +1.89 check`
    (workspace, `linearspan --all-features`, `linearspan-vml`) ALL PASS.
  - `tools/policy/check_policy.py` **PASS (`7/7`)**: 8 crates / 4-layer DAG,
    4 `#![forbid(unsafe_code)]`, 23 audited `unsafe` files, `286` `.rs` files,
    max prod LOC `1,548 <= 1,550`, **`506/506`** live oracle coverage and
    **`506/506`** benchmark coverage (`0` gaps, `495` exempt).
- **Tests, exhaustive `f32`, strict-provenance Miri & `.text` audit:**
  - Publishable workspace tests: **`1,164` passed / `0` failed** (`17`
    ignored); `linearspan --all-features` **`88/0`**; doctests **`147/0`**
    (workspace) + **`3/0`** (`linearspan --all-features`); pure-safe scalar
    fallback (`--no-default-features --features dense,sparse,fft,vml`)
    **`1,077/0`**; `linearspan-core --features serde` **`139/0`**. (Two
    pre-existing untouched `linearspan-bench` `timing.rs` Windows 100 ns QPC
    unit-test flakes and one pre-existing untouched Windows path-separator test
    in `tools/tests` [`74/75`] remain outside the publishable crates.)
  - `linearspan-vml` exhaustive `f32` & strict-provenance Miri (`0` VML edits
    after verification): `cargo test --release -p linearspan-vml --test
    exhaustive_f32` **PASS (`77.59s`)** across all **4,294,967,296** `f32` bit
    patterns (`< 1.0 ULP` for all 11 unary/dual kernels, `0.0 ULP` `sqrt`,
    `0`-ULP bitwise `sincos == (sin, cos)`); `zero_alloc_vml`
    `CountingAllocator == 0` across all 50 functions; `-Zmiri-strict-provenance`
    **PASS (`0` UB, `0` unsupported shims)** across `x86_64` (`31/31` +
    `zero_alloc_vml`), `miri-avx2` (`31/31`), and `miri-avx512` (`31/31`).
  - `.text` symbol-size audit (`tools/policy/check_text_sizes.py --binary
    target/release/linearspan-bench.exe --strict`): **PASS**, **`over_max = 0`**
    out of `9,050` filtered non-bench `linearspan*` symbols (largest symbol
    **`49.82 KiB`**, `51,014 B`; second `48.95 KiB`, `50,127 B`).
- **Release & SciPy differential oracles (`NumPy 2.5.5` / `SciPy 1.18.1`):**
  - `--oracles` **ALL PASS**: `NIST StRD 6/6`, `faer 0.23` `13/13`, `API
    coverage 23/23`, `AMD 0.2.2 4/4`.
  - `--scipy` **ALL PASS**: Core/Dense/Sparse `92/92`, Analytic `25/25`, Wave 4
    exact rational, `scipy.fft <= 2.06e-15`, VML Phase 1–2 (`0.5000–0.7302 ULP`),
    plus:
    - **Issue #56 `SparseLu` oracle (`13` standard + `2` extreme cases):**
      `worst_res = 1.15e-15`, `worst_diff = 5.05e-16`,
      `worst_logdet = 7.77e-16`.
    - **Issue #58 `RandomizedSvd` / `RandomizedSymEig` / Cholesky rank-1 oracle:**
      `RandomizedSvd` (`9` cases: `max_ortho = 2.74e-15`,
      `max_tail_ratio = 1.0000`), `RandomizedSymEig` (`7` cases:
      `max_ortho = 2.19e-15`, `max_ritz = 5.58e-13`), Cholesky rank-1
      update/downdate (`16` cases: `max_err = 2.83e-16`, `2` negative controls
      PASS).
    - **Issue #57 VML Phase-3 110/540-digit `Decimal` + SciPy ULP oracle (all `< 1.0 ULP`):**

| Kernel | Samples (`n`) | Decimal Checked | Max ULP (bound `< 1.0`) |
| --- | ---: | ---: | ---: |
| `sin_f64` | 65,536 | 20,750 | **0.7328** |
| `cos_f64` | 65,536 | 20,750 | **0.7278** |
| `sin_f32` | 65,536 | 16,047 | **0.6895** |
| `cos_f32` | 65,536 | 16,047 | **0.7273** |
| `tanh_f64` | 65,536 | 12,416 | **0.5439** |
| `tanh_f32` | 65,536 | 1,626 | **0.5342** |
| `erf_f64` | 32,768 | 8,908 | **0.7351** |
| `erfc_f64` | 32,768 | 14,443 | **0.7267** |
| `erf_f32` | 65,536 | 2,992 | **0.6936** |
| `erfc_f32` | 65,536 | 3,312 | **0.7570** |

### Issue #57 — `linearspan-vml` Phase-3 (`--bench-vml`, Zen 4 AVX-512)

| Kernel (`*_into`) | `n = 4,096` med (Gelem/s) | Ratio (`ref / ls`) | `n = 100,000` med (Gelem/s) | Ratio (`ref / ls`) | Baseline |
| --- | ---: | ---: | ---: | ---: | --- |
| `sin_f64_into` | `4.95 µs` (`0.83 Ge/s`) | **3.82×** | `119.30 µs` (`0.84 Ge/s`) | **3.73×** | `std-libm` |
| `cos_f64_into` | `4.91 µs` (`0.83 Ge/s`) | **3.65×** | `125.70 µs` (`0.80 Ge/s`) | **4.63×** | `std-libm` |
| `sincos_f64_into` | `5.63 µs` (`0.73 Ge/s`) | **5.91×** | `139.90 µs` (`0.71 Ge/s`) | **5.87×** | `std-libm` |
| `tanh_f64_into` | `5.81 µs` (`0.70 Ge/s`) | **5.22×** | `142.00 µs` (`0.70 Ge/s`) | **5.23×** | `std-libm` |
| `erf_f64_into` | `12.83 µs` (`0.32 Ge/s`) | **3.76×** | `324.55 µs` (`0.31 Ge/s`) | **3.75×** | `fdlibm-scalar` |
| `erfc_f64_into` | `16.24 µs` (`0.25 Ge/s`) | **3.26×** | `405.55 µs` (`0.25 Ge/s`) | **3.15×** | `fdlibm-scalar` |
| `sin_f32_into` | `2.43 µs` (`1.68 Ge/s`) | **5.40×** | `59.05 µs` (`1.69 Ge/s`) | **5.53×** | `std-libm` |
| `cos_f32_into` | `2.49 µs` (`1.65 Ge/s`) | **4.96×** | `61.30 µs` (`1.63 Ge/s`) | **4.99×** | `std-libm` |
| `sincos_f32_into` | `2.73 µs` (`1.50 Ge/s`) | **9.18×** | `67.70 µs` (`1.48 Ge/s`) | **9.05×** | `std-libm` |
| `tanh_f32_into` | `2.54 µs` (`1.61 Ge/s`) | **9.40×** | `61.25 µs` (`1.63 Ge/s`) | **9.55×** | `std-libm` |
| `erf_f32_into` | `5.21 µs` (`0.79 Ge/s`) | **7.23×** | `127.90 µs` (`0.78 Ge/s`) | **7.17×** | `fdlibm-scalar` |
| `erfc_f32_into` | `5.28 µs` (`0.78 Ge/s`) | **8.05×** | `129.20 µs` (`0.77 Ge/s`) | **7.89×** | `fdlibm-scalar` |

- Odd-tail check (`n = 257`, `*_into`): `f64` `sin` `0.81 Ge/s` (`3.69×`), `cos`
  `0.81 Ge/s` (`3.46×`), `sincos` `0.68 Ge/s` (`5.36×`), `tanh` `0.68 Ge/s`
  (`5.00×`), `erf` `0.30 Ge/s` (`3.59×`), `erfc` `0.24 Ge/s` (`3.14×`); `f32`
  `sin` `1.54 Ge/s` (`5.02×`), `cos` `1.51 Ge/s` (`4.69×`), `sincos` `1.41 Ge/s`
  (`8.91×`), `tanh` `1.48 Ge/s` (`8.65×`), `erf` `0.74 Ge/s` (`6.81×`), `erfc`
  `0.74 Ge/s` (`7.67×`).
- Aggregate Phase-3 (`--bench-coverage`, `n = 257`): 11 `f64` ops `6.57 µs` vs
  `12.35 µs` (**`1.88×`** vs `std-libm`); 11 `f32` ops `2.89 µs` vs `9.86 µs`
  (**`3.42×`** vs `std-libm`).

### Issue #58 — `linearspan-dense` Cholesky rank-1 & randomized decompositions (`--bench-coverage`, 1T vs `faer 0.23.2`)

| Workload | LinearSpan med (min) | `faer 0.23.2` med (min) | Ratio (`ref / ls`) |
| --- | ---: | ---: | ---: |
| `cholesky_rank1 upd+down N=128` vs `faer` LLT | `27.41 µs` (`26.92 µs`) | `124.89 µs` (`114.65 µs`) | **4.56×** |
| `Cholesky::rank1 upd+down N=128` vs `faer` LLT | `27.33 µs` (`26.58 µs`) | `117.60 µs` (`115.37 µs`) | **4.30×** |
| `cholesky_rank1 upd+down N=512` vs `faer` LLT | `376.43 µs` (`363.55 µs`) | `2.56 ms` (`2.49 ms`) | **6.81×** |
| `Cholesky::rank1 upd+down N=512` vs `faer` LLT | `378.07 µs` (`366.65 µs`) | `2.50 ms` (`2.49 ms`) | **6.62×** |
| `RandomizedSvd::factor_into 1000×200 k=16` | `2.26 ms` (`2.19 ms`) | `9.98 ms` (`9.66 ms`) | **4.42×** |
| `RandomizedSymEig all methods 128×128 k=10` | `777.67 µs` (`748.50 µs`) | `1.14 ms` (`1.12 ms`) | **1.47×** |
| `RandomizedSymEig::factor_into 1000×1000 k=16` | `6.66 ms` (`6.13 ms`) | `139.46 ms` (`138.98 ms`) | **20.95×** |

### Issue #56 — `linearspan-sparse` `COLAMD` & left-looking `SparseLu` (`--bench-coverage` & `--bench` Regime 4, 1T vs `faer 0.23.2`)

| Workload | LinearSpan med (min) | `faer 0.23.2` med (min) | Ratio (`ref / ls`) |
| --- | ---: | ---: | ---: |
| `COLAMD order + csc n=144` | `58.54 µs` (`57.65 µs`) | `69.50 µs` (`67.47 µs`) | **1.19×** |
| `Directed k-NN N=2000 SparseLu cold factor` | `4.17 ms` (`4.11 ms`) | `4.52 ms` (`4.39 ms`) | **1.08×** |
| `Directed k-NN N=2000 SparseLu refactor+logdet` | `2.79 ms` (`2.77 ms`) | `2.59 ms` (`2.55 ms`) | `0.93×` |
| `Directed k-NN N=2000 SparseLu solve_into` | `51.33 µs` (`50.67 µs`) | `52.19 µs` (`51.09 µs`) | **1.02×** |
| `Directed k-NN N=2000 SparseLu solve_t_into` | `61.80 µs` (`61.34 µs`) | `50.88 µs` (`50.14 µs`) | `0.82×` |
| `Directed k-NN N=10000 SparseLu cold factor` | `37.51 ms` (`37.19 ms`) | `18.44 ms` (`18.24 ms`) | `0.49×` |
| `Directed k-NN N=10000 SparseLu refactor+logdet` | `29.75 ms` (`29.52 ms`) | `8.22 ms` (`8.05 ms`) | `0.28×` |
| `Directed k-NN N=10000 SparseLu solve_into` | `351.00 µs` (`341.57 µs`) | `419.02 µs` (`412.02 µs`) | **1.19×** |
| `Directed k-NN N=10000 SparseLu solve_t_into` | `473.99 µs` (`470.05 µs`) | `431.84 µs` (`420.12 µs`) | `0.91×` |

- **Fill diagnostics & honest architectural trade-off:** `N = 2,000` produces
  `nnz(A) = 12,000`, `nnz(L) = 37,576`, `nnz(U) = 43,593`
  (`log|det| = -160.836293`); `N = 10,000` produces `nnz(A) = 60,000`,
  `nnz(L) = 284,609`, `nnz(U) = 327,796` (`log|det| = -801.068316`). LinearSpan's
  simplicial left-looking Gilbert–Peierls solver beats `faer 0.23.2` on
  `COLAMD` (`1.19×`), `N = 2,000` cold factor (`1.08×`), and forward
  `solve_into` (`1.02×` at `N = 2,000`, `1.19×` at `N = 10,000`), while
  trailing `faer`'s supernodal sparse LU on `N = 10,000` cold factor (`0.49×`)
  and numeric refactor (`0.28×`), motivating Track 6 BLAS-3 supernodal sparse LU.
- **Existing Regimes 1–5 regression check:** Zero regressions on existing
  workloads (`GEMM N=1024`: `72.13 GF/s` 1T / `281.13 GF/s` 4T, `0.98×` vs
  `faer`; `Cholesky N=1024`: `47.23 GF/s` 1T `0.98×` / `123.86 GF/s` 4T
  `1.29×`; `LU N=1024`: `56.47 GF/s` 1T `1.31×` / `176.46 GF/s` 4T `2.30×`;
  `ColPivQr N=1024`: `42.40 GF/s` 1T `1.45×` / `98.03 GF/s` 4T `1.78×`;
  `SymEig N=1024`: `116.35 ms` 1T `1.31×` / `44.66 ms` 4T `1.55×`; `ThinSvd
  N=1024`: `251.93 ms` 1T `1.31×` / `94.22 ms` 4T `1.96×`; `2D Grid 50×50
  SparseChol+solve`: `904.60 µs` `1.52×` vs `faer`; `AMD order + strict fill`:
  `317.65 µs` `1.82×` vs `amd 0.2.2`; `gram_xtwx 50k×20 fused` 4T: `79.72 GF/s`
  `8.52×` vs `faer`).

## Supernodal Panel `SparseLu` v4 upgrade on 2026-12-31

Upgraded `#56` `SparseLu` in `linearspan-sparse` (`#![forbid(unsafe_code)]`)
from the Wave 4 simplicial left-looking engine to a pure-safe **supernodal
left-looking panel LU** engine (`PANEL_W = 32`, relaxed supernodes with
`linearspan-blas` BLAS-3 `GEMM` updates, SoA panel workspace,
`ORDINARY_L21_FLAG` exact-GEMM range guard, `4×4` register-tiled supernodal
solves) plus a fail-closed `SamePattern_SameRowPerm` in-place static-pivot
`refactor_into` fast path (`try_refactor_same_pivots`) with automatic bail-out
to dynamic supernodal LU on missing fill or threshold-pivot violation.

Measured on the same quiet Windows `x86_64` AVX-512 host (`16` logical CPUs,
Zen 4 runtime-dispatched `avx512f+dq+bw+vl+cd+fma` without
`-C target-cpu=native`, base commit `3999ee6dc151` v4 working tree, crate
`0.1.6`, `rustc 1.100.1 (20ddd0171 2026-11-25)`, MSRV `1.89` verified via
`cargo +1.89`, `CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`, host CPU
utilization `2.2%–7.3%` — pre-bench `3.69%`, `3.17%`, `2.97%`; post-bench
`2.16%`, `2.85%`, `7.33%`, all `< 15%`):

- **Static, policy, docs, MSRV 1.89, tests & `.text` audit:**
  - `cargo fmt --all -- --check`, all 4 `cargo clippy -D warnings` gates
    (workspace, `linearspan-bench`, pure-safe `--no-default-features --features
    dense,sparse,fft,vml`, and `linearspan --all-features`), `RUSTDOCFLAGS="-D
    warnings" cargo doc` (workspace + `--all-features`), and `cargo +1.89
    check` (workspace + `--all-features`) ALL PASS (`0` warnings).
  - `tools/policy/check_policy.py` **PASS (`7/7`)**: 8 crates / 4-layer DAG,
    4 `#![forbid(unsafe_code)]`, 23 audited `unsafe` files, `289` `.rs` files,
    max prod LOC `1,548 <= 1,550`, **`506/506`** live oracle coverage and
    **`506/506`** benchmark coverage (`0` gaps, `495` exempt).
  - Tests & zero-allocation proof: `linearspan-sparse` (SIMD +
    `--no-default-features` pure-safe scalar fallback) **`156` passed, `0`
    failed** (`2` pre-existing manual profiling tests ignored), `sparse_lu`
    **`13/13`** (including static-refactor & bail-out adversarial regression
    tests), `linearspan --all-features --test public_api` **`36/36`**,
    `linearspan-sparse` doctests **`8/8`**, and standalone `zero_alloc_sparse`
    **PASS** on supernodal `n_lu = 81 >= 32` proving **`CountingAllocator == 0`**
    across both static-pivot `refactor_into` hits and dynamic pivot-flip
    bail-outs, ordinary $\leftrightarrow 10^{\pm 300}$ scale transitions, and
    supernodal `solve_into`/`solve_transpose_into`/`solve_mat_into`.
  - Release & SciPy oracles: `--oracles` **ALL PASS** (`NIST StRD 6/6`,
    `faer 0.23` `13/13`, `API coverage 23/23` incl. `SparseLu` `max = 3.90e-16`
    vs `tol = 1e-12`, `AMD 0.2.2 4/4`); `--scipy` **ALL PASS** (`NumPy 2.5.5`
    / `SciPy 1.18.1`: Core/Dense/Sparse `92/92`, Analytic `25/25`, Issue #56
    `SciPy SparseLu` `13` standard + `2` extreme cases: **`worst_res = 1.55e-15`**,
    **`worst_diff = 4.83e-16`**, **`worst_logdet = 2.57e-16`**).
  - `.text` symbol-size audit (`tools/policy/check_text_sizes.py --strict`):
    **PASS** (`over_max = 0` out of `9,088` filtered non-bench symbols; largest
    non-bench symbol **`49.82 KiB`** / `51,014 B`; largest `linearspan_sparse`
    symbol `49.39 KiB` / `50,579 B`, all strictly `<= 64 KiB`).

### Directed k-NN `SparseLu`: Simplicial -> Supernodal v3 -> Supernodal v4 (`--bench` Regime 4, 1T vs `faer 0.23.2`)

| Workload | Simplicial (Wave 4) | Supernodal v3 | Supernodal v4 med (min) | v4 vs Simp | `faer 0.23.2` (v4 run) | Ratio vs `faer` (`Simp -> v3 -> v4`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `N=2000 cold factor` | `4.17 ms` | `2.99 ms` | **`2.94 ms`** (`2.81 ms`) | **1.42×** | `4.52 ms` (`4.26 ms`) | `1.08× -> 1.53× ->` **`1.54×`** |
| `N=2000 refactor+logdet` | `2.79 ms` | `1.67 ms` | **`1.06 ms`** (`1.04 ms`) | **2.63×** | `2.60 ms` (`2.55 ms`) | `0.93× -> 1.55× ->` **`2.44×`** |
| `N=2000 solve_into` | `51.33 µs` | `43.97 µs` | **`42.84 µs`** (`42.18 µs`) | **1.20×** | `49.41 µs` (`47.13 µs`) | `1.02× -> 1.18× ->` **`1.15×`** |
| `N=2000 solve_t_into` | `61.80 µs` | `39.43 µs` | **`39.30 µs`** (`38.32 µs`) | **1.57×** | `50.80 µs` (`49.27 µs`) | `0.82× -> 1.30× ->` **`1.29×`** |
| `N=10000 cold factor` | `37.51 ms` | `19.00 ms` | **`19.10 ms`** (`18.91 ms`) | **1.96×** | `18.64 ms` (`18.55 ms`) | `0.49× -> 0.98× ->` **`0.98×`** |
| `N=10000 refactor+logdet` | `29.75 ms` | `12.05 ms` | **`8.15 ms`** (`8.06 ms`) | **3.65×** | `8.30 ms` (`8.21 ms`) | `0.28× -> 0.71× ->` **`1.02×`** |
| `N=10000 solve_into` | `351.00 µs` | `338.29 µs` | **`336.56 µs`** (`320.20 µs`) | **1.04×** | `440.48 µs` (`432.15 µs`) | `1.19× -> 1.31× ->` **`1.31×`** |
| `N=10000 solve_t_into` | `473.99 µs` | `326.46 µs` | **`323.09 µs`** (`292.60 µs`) | **1.47×** | `438.39 µs` (`428.95 µs`) | `0.91× -> 1.37× ->` **`1.36×`** |

- **Highlights & fill diagnostics:** Beats `faer 0.23.2` on **7 / 8**
  `SparseLu` workloads (`1.15×–2.44×` at `N = 2,000`; `1.02×–1.36×` on
  `N = 10,000` `refactor+logdet`, `solve_into`, and `solve_t_into`) and
  reaches `0.98×` parity on `N = 10,000` cold factor (`19.10 ms` vs `18.64 ms`).
  Full 5-stage `N = 10,000` `refactor+logdet` progression: Simplicial
  (`29.75 ms`, `0.28×`) -> v1 (`14.30 ms`, `0.57×`) -> v2 (`12.64 ms`, `0.64×`)
  -> v3 (`12.05 ms`, `0.71×`) -> **v4 (`8.15 ms` med / `8.06 ms` min, `1.02×`
  vs `faer` `8.30 ms`, `3.65×` over Simplicial)**. Supernodal fill diagnostics:
  `N = 2,000` `nnz(A) = 12,000`, `nnz(L) = 41,256`, `nnz(U) = 43,593`,
  `log|det| = -160.836293`; `N = 10,000` `nnz(A) = 60,000`,
  `nnz(L) = 306,139`, `nnz(U) = 327,796`, `log|det| = -801.068316` (exact
  determinant match).
- **Small coverage suite (`--bench-coverage`, `n = 144`, 1T vs `faer 0.23.2`):**
  `COLAMD order + csc n=144` `56.02 µs` (`54.65 µs` min) vs `65.75 µs`
  (**`1.17×`**), `SymbolicLu + SparseLu factor/refactor` `469.05 µs`
  (`409.40 µs` min) vs `299.80 µs` (`0.64×`), `SparseLu solve/t/mat (+_into)`
  `18.46 µs` (`18.35 µs` min) vs `11.46 µs` (`0.62×`).
- **Existing Regimes 1–5 regression check:** Zero regressions on untouched
  dense and sparse workloads (`2D Grid 50×50 SparseChol+solve`: `895.75 µs`
  **`1.56×`** vs `faer`; `SparseChol solve only`: `35.80 µs` **`1.47×`**;
  `AMD order + strict fill`: `309.00 µs` **`1.88×`** vs `amd 0.2.2`;
  `HP n=100k b=2 solve (reuse)`: `275.60 µs` **`1.47×`**; `GEMM N=1024`:
  `71.85 GF/s` 1T `0.98×` / `271.80 GF/s` 4T `0.97×`; `LU N=1024`:
  `56.92 GF/s` 1T **`1.34×`** / `175.29 GF/s` 4T **`2.32×`**; `ColPivQr N=1024`:
  `42.58 GF/s` 1T **`1.44×`** / `99.25 GF/s` 4T **`1.79×`**; `SymEig N=1024`:
  `115.98 ms` 1T **`1.31×`** / `44.99 ms` 4T **`1.52×`**; `ThinSvd N=1024`:
  `250.66 ms` 1T **`1.30×`** / `94.30 ms` 4T **`1.95×`**; `gram_xtwx 50k×20
  fused (4T)`: `78.74 GF/s` **`8.61×`** vs `faer`).

## Core SIMD Finite Validation (#59), Short-Slice BLAS-1 (#60) & AVX-512 16×16 `f32` Tile Transpose (#61) on 2026-12-31

Shipped three targeted Layer 0 / Layer 1 kernel upgrades (`#59` 4-ISA
`sNaN`-exception-free SIMD finite validation in `linearspan-core` with default
`simd = []`, `#60` register-direct short-slice BLAS-1 fast-paths and
alignment-peeled exponent pre-scans in `linearspan-blas`, and `#61` hoisted
zero-boundary EVEX `16×16` ZMM `f32` / narrow `1..=15` strided tile
transposes in `simd/x86_tile.rs`) plus the dedicated `--bench-micro` /
`--bench-micro-tsv` micro-benchmark suite (`188` data rows + `1` header row,
canonical 17-column TSV).

Measured against pre-change baseline `6bf1d9a` (quiet-host CPU `12.31%–13.26%`)
on the same quiet Windows `x86_64` AVX-512 host (`sse4.2,avx,avx2,fma,f16c,bmi2,avx512f,avx512dq,avx512bw,avx512vl,avx512cd`,
runtime-dispatched without `-C target-cpu=native`, `rustc 1.100.1`, `--release`,
`CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4`, Free RAM `15.86–16.03 / 31.10 GiB`,
all quiet-host 3×1 s CPU loads `< 15%`: `--bench-micro` `6.12% -> 4.61%`,
`--sweeps` `10.35% -> 10.72%`, `--bench-icache` `13.76% -> 14.37%`):

- **Static, policy, MSRV 1.89, tests, oracles & Miri (`100%` GREEN):**
  - `cargo fmt --all -- --check`, all 4 `cargo clippy -D warnings` profiles
    (workspace, `linearspan-bench`, pure-safe `--no-default-features --features
    dense,sparse,fft,vml`, and `linearspan --all-features`), `cargo deny`,
    `RUSTDOCFLAGS="-D warnings" cargo doc` (workspace + `--all-features`), and
    `cargo +1.89 check --all-targets` (`msrv`) ALL PASS.
  - `tools/policy/check_policy.py` **PASS (`7/7`)**: 8 crates / 4-layer DAG,
    26 audited `unsafe` files, `296` `.rs` files, max prod LOC `1,548 <= 1,550`,
    **`506/506`** live oracle coverage and **`506/506`** benchmark coverage
    (`0` gaps).
  - Tests & live oracles: `cargo test --workspace --exclude linearspan-bench`,
    `cargo test --doc --workspace`, `--no-default-features` scalar fallback
    (`linearspan-blas` and full workspace), `tests/short_blas1.rs`,
    `zero_alloc_arena`, `zero_alloc_blas`, `--oracles`, `--scipy`, and
    `--bench-micro-tsv` (`189` rows, all `17` columns) ALL PASS.
  - Strict-provenance Miri (`-Zmiri-strict-provenance`, `0` UB, `0`
    unsupported shims): `linearspan-core` `validate` (`13` passed × `x64` /
    `AVX2+FMA` / `AVX-512+FMA`) + `zero_alloc_arena`; `linearspan-blas`
    `x86_tile` (`x64` / `AVX2+FMA` / `AVX-512+FMA`), `x86_avx512_eft`
    (`x64` / `AVX2+FMA` / `AVX-512+FMA`), `x86_avx2_vec` (`x64` / `AVX2+FMA`),
    and `x86_avx512_blas12` (`x64` / `AVX-512+FMA`).
- **`.text` symbol-size audit (`tools/policy/check_text_sizes.py --strict`) &
  Regime 10 cold-iCache (`--bench-icache`):**
  - `.text --strict` **PASS**: `over_max = 0`, `warn = 11`, max non-bench
    symbol (`SmallQr` callee) **`49.82 KiB` (`51,014 B`)** unchanged vs
    `6bf1d9a`, total filtered `.text` `9,814.9 KiB -> 9,832.9 KiB`
    (`+18.0 KiB` / `+0.18%`, reduced `-15.6 KiB` from pre-fix `9,848.5 KiB`).
  - Regime 10 `icache_interleaved_5kernels` (16 steps, ~37 KiB, `Par::Seq`):
    `216.15 µs` (`213.65 µs` min, `1.38×` vs `298.55 µs`) at `6bf1d9a` ->
    **`217.20 µs`** (`215.20 µs` min, **`1.37×`** vs `297.30 µs`, `+0.5%`
    flat; `max_rel_err = 7.18e-16`, `0` reallocs).

### Issue #59 — 4-ISA SIMD finite validation (`--bench-micro`, 1T)

| Workload | LinearSpan med (min) | Throughput | Scalar ref med (min) | Ratio (`scalar / ls`) |
| --- | ---: | ---: | ---: | ---: |
| `validate_f64 clean len=63` | `10.8 ns` (`10.8 ns`) | `46.45 GB/s` | `25.3 ns` (`22.5 ns`) | **2.33×** |
| `validate_f64 clean len=64` | `7.8 ns` (`7.8 ns`) | `65.75 GB/s` | `25.3 ns` (`22.8 ns`) | **3.25×** |
| `validate_f64 clean len=128` | `9.1 ns` (`9.1 ns`) | `112.22 GB/s` | `52.6 ns` (`32.7 ns`) | **5.77×** |
| `validate_f64 clean len=1,024` | `38.2 ns` (`33.4 ns`) | **`214.45 GB/s`** | `246.1 ns` (`232.8 ns`) | **6.44×** |
| `validate_f64 clean len=65,536` | `3.45 µs` (`3.41 µs`) | `152.06 GB/s` | `24.85 µs` (`18.52 µs`) | **7.21×** |
| `validate_f64 clean len=65,537 off=1` | `3.72 µs` (`3.65 µs`) | `140.99 GB/s` | `24.80 µs` (`18.57 µs`) | **6.67×** |
| `validate_f64 clean len=4,194,304` | `288.95 µs` (`273.10 µs`) | `116.13 GB/s` | `1.38 ms` (`1.17 ms`) | **4.76×** |
| `validate_f32 clean len=64` | `5.2 ns` (`5.2 ns`) | `48.88 GB/s` | `22.1 ns` (`14.2 ns`) | **4.23×** |
| `validate_f32 clean len=128` | `8.2 ns` (`7.8 ns`) | `62.82 GB/s` | `47.7 ns` (`34.0 ns`) | **5.86×** |
| `validate_f32 clean len=1,024` | `21.5 ns` (`21.4 ns`) | **`190.51 GB/s`** | `317.3 ns` (`295.4 ns`) | **14.76×** |
| `validate_f32 clean len=65,536` | `1.75 µs` (`1.74 µs`) | `149.80 GB/s` | `19.66 µs` (`18.95 µs`) | **11.24×** |
| `validate_f32 clean len=65,537 off=1` | `1.88 µs` (`1.85 µs`) | `139.35 GB/s` | `19.37 µs` (`18.75 µs`) | **10.30×** |
| `validate_f32 clean len=4,194,304` | `147.85 µs` (`147.00 µs`) | `113.47 GB/s` | `1.22 ms` (`1.21 ms`) | **8.25×** |
| `validate_f64 mid/late hit (len=1,048,576)` | `33.91 µs` / `69.67 µs` | `123.70` / `120.40 GB/s` | `179.00 µs` / `355.86 µs` | **5.28×** / **5.11×** |
| `validate_f32 mid/late hit (len=1,048,576)` | `17.05 µs` / `35.25 µs` | `123.00` / `118.99 GB/s` | `155.57 µs` / `311.40 µs` | **9.12×** / **8.83×** |

*(Early non-finite hits at `idx = 3` in a `1,048,576`-element array terminate
after the first `4 KiB` block in `50.6 ns` (`f64`) / `50.1 ns` (`f32`) without
reading remaining blocks.)*

### Issue #60 — Short-slice BLAS-1 fast-paths (`6bf1d9a` -> Final Sweep 4 & `--bench-micro`, 1T)

Initial Wave 4 benchmarking caught regression cliffs when `N = 16, 32` were
staged through `[0.0_f64; 32]` stack buffers and `#[inline(never)]` `*_long`
wrappers (`vec_add_in_place N=16` `18.9 ns` `+92.9%`, `scale_into N=16/32`
`17.6 / 22.0 ns`, `axpy len=32` `13.0 ns`). Replacing the 32-element stack
stage with register-direct `SHORT_REG_MAX = 4` (`[0.0; 4]` + `commit_short4`),
`ELEMWISE_AVX2_MIN = 5`, `WIDEN_F32_AVX2_MIN = 8`, `SHORT_AXPY_MAX = 16`,
`SHORT_FMA_MAX = 15`, non-`sret` `*_fast -> bool` dispatch with cold-outlined
scalar fallbacks, and independent `align64_peel` dual-ZMM / `align32_peel`
pre-scans eliminated the short/medium cliffs:

| Sweep 4 Workload | `6bf1d9a` med (`ref/ls`) | Wave 4 Pre-Fix | Final med (`ref/ls`) | Delta vs `6bf1d9a` |
| --- | ---: | ---: | ---: | ---: |
| `vec_add_in_place N=3` | `8.7 ns` (`0.29×`) | `8.4 ns` | `8.2 ns` (`0.31×`) | **−5.7%** |
| `scale_into N=3` | `14.9 ns` (`0.07×`) | `14.2 ns` | `14.0 ns` (`0.08×`) | **−6.0%** |
| `xpby N=3` | `10.9 ns` (`0.36×`) | `10.0 ns` | `9.7 ns` (`0.41×`) | **−11.0%** |
| `widen_f32_to_f64 N=3` | `2.9 ns` (`0.48×`) | `3.0 ns` | `2.6 ns` (`0.55×`) | **−10.3%** |
| `vec_add_in_place N=7` | `8.8 ns` (`0.28×`) | `9.3 ns` | `7.7 ns` (`0.33×`) | **−12.5%** |
| `xpby N=7` | `11.1 ns` (`0.81×`) | `11.5 ns` | `9.9 ns` (`0.88×`) | **−10.8%** |
| `vec_add_into N=16` | `9.7 ns` (`0.48×`) | `8.8 ns` | `8.9 ns` (`0.52×`) | **−8.2%** |
| `vec_add_in_place N=16` | `9.8 ns` (`0.46×`) | `18.9 ns` (`+92.9%`) | **`8.8 ns`** (`0.51×`) | **−10.2%** |
| `scale_into N=16` | `13.4 ns` (`0.33×`) | `17.6 ns` (`+31.3%`) | `14.4 ns` (`0.29×`) | `+7.5%` |
| `xpby N=16` | `13.2 ns` (`1.55×`) | `16.0 ns` (`+21.2%`) | **`12.0 ns`** (`1.57×`) | **−9.1%** |
| `scale_into N=32` | `17.4 ns` (`0.54×`) | `22.0 ns` (`+26.4%`) | `17.8 ns` (`0.53×`, min `17.3`) | `+2.3%` |
| `hadamard_mul_into N=32` | `22.2 ns` (`0.80×`) | `21.4 ns` | **`18.7 ns`** (`0.42×`) | **−15.8%** |
| `widen_f32_to_f64 N=32` | `7.2 ns` (`0.56×`) | `6.0 ns` | **`4.9 ns`** (`0.72×`) | **−31.9%** |
| `vec_add_into N=64` | `16.7 ns` (`1.06×`) | `20.6 ns` (`+23.4%`) | **`15.9 ns`** (`1.04×`) | **−4.8%** |
| `vec_add_in_place N=64` | `16.1 ns` (`1.03×`) | `18.3 ns` (`+13.7%`) | `16.5 ns` (`1.02×`, min `16.0`) | `+2.5%` |
| `vec_add_into N=2048` | `404.8 ns` (`1.38×`) | `463.4 ns` | `450.2 ns` (`1.21×`) | `+11.2%` |
| `hadamard_mul_into N=2048` | `391.0 ns` (`1.39×`) | `460.1 ns` | `445.9 ns` (`1.23×`) | `+14.0%` |
| `xpby N=2048` | `366.9 ns` (`7.11×`) | `295.9 ns` | **`334.7 ns`** (`7.08×`) | **−8.8%** |
| `dot_f32 N=2048` | `186.9 ns` (`2.32×`) | `190.7 ns` | **`179.3 ns`** (`2.42×`) | **−4.1%** |

*(Honest `N = 2048` note: on two-input `16 KiB` checked operations
`vec_add_into` and `hadamard_mul_into`, independent per-slice `align64_peel`
dual-ZMM pre-scans eliminate 64B cache-line-split stalls across mismatched
heap alignments while staying **`1.21×–1.23×`** faster than `faer 0.23.2`,
and `widen_f32_to_f64` / `dot_f32` / `argmax_abs` remain flat or faster.)*

Selected `--bench-micro` `axpy` highlights (`1T`, amortized `ns/call`):
`alpha = 0.375` direct runs `4.0–6.2 ns` across `len = 1..15`, `5.6 ns` at
`len = 16` (`1.07×` vs `faer 0.23.2`), `9.8 / 10.1 ns` at `len = 31 / 32`
(down from `13.1 / 13.0 ns` pre-fix; `1.10× / 1.07×` vs `faer`), `8.1 ns` at
`len = 33` (`1.33×` vs `faer` / `5.15×` vs scalar), and **`10.8 ns`** at
`len = 64` (**`1.98×`** vs `faer` / `7.78×` vs scalar), while hoisting inside
`with_fma` reaches `7.1 ns` at `len = 33` (`1.40×` vs `faer`) and **`9.8 ns`**
at `len = 64` (**`2.24×`** vs `faer` / `8.26×` vs scalar). `alpha = ±1.0`
runs `3.5–6.2 ns` across `len = 1..15` and `11.3–11.4 ns` at `len = 64`
(`1.42×–1.43×` vs `faer`).

### Issue #61 — AVX-512 16×16 `f32` & hoisted strided tile transpose (`6bf1d9a` -> Final Sweep 5 & `--bench-micro`, 1T)

Initial Wave 4 benchmarking caught `64×64` `f64`/widening regressions of
`+31.4%..+36.8%` (`830.8 ns`, `769.1 ns`, `677.3 ns`) and `8×32 f64` `+8.3%`
caused by out-of-line `tile_*_avx512` helper calls triggering Windows x64
`xmm6..xmm14` spills and per-tile `vzeroupper`. Replacing out-of-line tile
helpers with a single entry `check_2d_spans` guard, single-op raw-pointer
leaves, zero-boundary EVEX inline macros (`transpose16_u32!`,
`transpose16x8_u32_zmm!`, `transpose8_f64!`), and `while` induction loops
eliminated every Sweep 5 cliff while delivering large `f32` and large-stride
gains:

| Sweep 5 Workload | `6bf1d9a` med (`ref/ls`) | Wave 4 Pre-Fix | Final med (`ref/ls`) | Delta vs `6bf1d9a` |
| --- | ---: | ---: | ---: | ---: |
| `col_to_row f64 8×8` | `42.3 ns` (`1.71×`) | `32.9 ns` | **`33.6 ns`** (`2.09×`) | **−20.6%** |
| `col_to_row f64 16×8` | `51.2 ns` (`2.78×`) | `43.3 ns` | **`35.4 ns`** (`3.97×`) | **−30.9%** |
| `col_to_row f64 8×32` | `59.2 ns` (`4.75×`) | `64.1 ns` (`+8.3%`) | **`46.5 ns`** (`6.05×`) | **−21.5%** |
| `row_to_col_widen 8×32` | `85.0 ns` (`3.22×`) | `58.0 ns` | **`56.9 ns`** (`4.72×`) | **−33.1%** |
| `col_to_row f64 64×64` | `612.6 ns` (`7.85×`) | `830.8 ns` (`+35.6%`) | **`589.7 ns`** (`7.94×`, min `551.2`) | **−3.7%** |
| `col_to_row_widen 64×64` | `562.1 ns` (`7.99×`) | `769.1 ns` (`+36.8%`) | `579.6 ns` (`7.81×`, min `556.4`) | `+3.1%` (min flat) |
| `row_to_col_widen 64×64` | `515.5 ns` (`9.00×`) | `677.3 ns` (`+31.4%`) | **`512.2 ns`** (`9.01×`, min `501.3`) | **−0.6%** |
| `col_to_row f64 16×8 ld=65536` | `1.58 µs` (`pow2/odd=0.940×`) | `1.10 µs` | **`863.7 ns`** (`pow2/odd=0.812×`) | **−45.3%** |
| `col_to_row f64 8×32 ld=65536` | `7.24 µs` (`pow2/odd=1.004×`) | `5.36 µs` | **`6.26 µs`** (`pow2/odd=0.940×`) | **−13.5%** |

Selected `--bench-micro` `#61` `f32` and `f64`/widening guard highlights (`1T`):

| Workload (`--bench-micro`) | LinearSpan med (min) | Throughput | Baseline med | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `row_to_col f32 64×1` (`src_rs=1, dst_ld=64`) | `28.1 ns` (`27.9 ns`) | `18.22 GB/s` | `49.7 ns` (scalar) | **1.77×** |
| `row_to_col f32 64×7` (`src_rs=7, dst_ld=64`) | `74.1 ns` (`73.2 ns`) | `48.38 GB/s` | `335.7 ns` (scalar) | **4.53×** |
| `row_to_col f32 64×15` (`src_rs=15, dst_ld=64`) | `86.6 ns` (`85.5 ns`) | `88.70 GB/s` | `719.9 ns` (scalar) | **8.31×** |
| `row_to_col f32 64×16` (`src_rs=17, dst_ld=64`) | `89.9 ns` (`88.4 ns`) | `91.16 GB/s` | `768.5 ns` (scalar) | **8.55×** |
| `row_to_col f32 64×32` (`src_rs=33, dst_ld=64`) | `150.4 ns` (`142.9 ns`) | **`108.92 GB/s`** | `1.63 µs` (scalar) | **10.85×** |
| `row_to_col f32 64×48` (`src_rs=49, dst_ld=64`) | `205.1 ns` (`203.0 ns`) | **`119.83 GB/s`** | `2.30 µs` (scalar) | **11.20×** |
| `row_to_col f32 64×64` (`src_rs=65, dst_ld=64`) | `319.7 ns` (`312.5 ns`) | **`102.48 GB/s`** | `3.05 µs` (scalar) | **9.53×** |
| `col_to_row f32 64×64 ld=65536 vs 65537` | `495.3 ns` (`485.9 ns`) | `66.15 GB/s` | `793.8 ns` (`ld=65537`) | `pow2/odd=0.62×` |
| `col_to_row f32 496×16 ld=65536 vs 65537` | `892.8 ns` (`879.8 ns`) | `71.12 GB/s` | `1.49 µs` (`ld=65537`) | `pow2/odd=0.60×` |
| `col_to_row f32 496×64 ld=65536 vs 65537` | `3.70 µs` (`3.63 µs`) | `68.61 GB/s` | `5.74 µs` (`ld=65537`) | `pow2/odd=0.64×` |
| `col_to_row f64 64×32` (`dst_rs=33`) | `257.4 ns` (`252.3 ns`) | **`127.30 GB/s`** | `1.53 µs` (scalar) | **5.96×** |
| `row_to_col_widen f32->f64 64×32` (`src_rs=33`) | `236.3 ns` (`235.2 ns`) | `104.00 GB/s` | `1.61 µs` (scalar) | **6.81×** |

*(Across all 10 `col_to_row f32 ld=65536 vs 65537` workloads spanning heights
`64` and `496` and widths `7, 15, 16, 32, 64`, `pow2/odd` stays in
`0.60×–0.92×` with zero power-of-two cache-set cliff.)*

## Zero-OS-`libm` VML + Pure-Rust `powi*` (#57) & Incremental / Certified Orthogonal Projectors (#62) on 2026-12-31

Implemented two Wave B deliverables on top of `0f3d0d1`:

1. **`#57` follow-up (`linearspan-vml`):** Replaced unguarded scalar
   `.mul_add(` calls with 100% safe IEEE-754 single-rounding `soft_fma_f64` /
   `soft_fma_f32` plus hardware-FMA `X86ScalarF{64,32}` tails, eliminating all
   `3,421` OS-`libm` (`fma`/`fmaf`) calls from `linearspan-vml` (enforced
   mechanically by 8th policy check `vml-no-libm` in `check_policy.py` and
   `tools/policy/check_vml_no_libm.py`), clamped `payne_hanek_pio2_f64`, and
   added 6 pure-Rust integer-exponent power APIs (`powi_f64`, `powi_f32`,
   `powi_scalar_f{64,32}_{into,in_place}`, expanding VML from `50` to `56`
   functions with `0` new `unsafe` files).
2. **`#62` (`linearspan-dense`, `#![forbid(unsafe_code)]`):** Added
   zero-allocation $O(m \cdot r)$ incremental 1-column append on
   `WeightedOrthogonalProjector` (`with_capacity`, `capacity_cols`,
   `tolerance`, `reset()`, `append_col_workspace_bytes`,
   `append_col_in_place[_with_frame]`, `0`-ULP parity with `build`,
   `projector/apply.rs` untouched), plus isolated sibling strict non-FMA
   `CertifiedMgs2Projector` and `Mgs2ColStatus` with incremental certification
   metadata (`r_factor`, `r_inv_factor`, `r_inv_norm_bound`,
   `orthogonality_defect` via pure non-FMA `Dot2`, `row_leverage_sq`) and
   non-asymptotic componentwise residual error bounds (`project_certified*`).

Measured on the same quiet Windows `x86_64` AVX-512 host (`16` logical CPUs,
runtime-dispatched `sse4.2,avx,avx2,fma,f16c,bmi2,avx512f,avx512dq,avx512bw,avx512vl,avx512cd`
without `-C target-cpu=native`, `rustc 1.100.1 (20ddd0171 2026-11-25)`, MSRV
`1.89` verified via `cargo +1.89`, `--release`, `CARGO_BUILD_JOBS=4`,
`RAYON_NUM_THREADS=4`, NumPy `2.5.5` / SciPy `1.18.1`, all quiet-host 3×1 s
CPU loads `< 15%`: `--bench-vml` `10.36% -> 11.23%`, `--bench-coverage`
`4.80% -> 11.87%`, `--bench-wave4` `4.68% -> 5.57%`):

- **Static, policy, zero-OS-`libm`, Miri, tests, oracles & `.text` (`100%` GREEN):**
  - `cargo fmt --all -- --check`, all 4 `cargo clippy -D warnings` profiles
    (workspace, `linearspan-bench`, pure-safe `--no-default-features --features
    dense,sparse,fft,vml`, and `linearspan --all-features`), `cargo deny`,
    `RUSTDOCFLAGS="-D warnings" cargo doc` (workspace + `--all-features`),
    `cargo +1.89 check --workspace --all-targets`, and `test_vml_no_libm.py`
    (`6/6`) ALL PASS.
  - `tools/policy/check_policy.py` **PASS (`8/8`)**: `8` crates / 4-layer DAG,
    `4` `#![forbid(unsafe_code)]`, `26` audited `unsafe` files, `303` `.rs`
    files, max prod LOC `1,548 <= 1,550`, **`529/529`** live oracle coverage
    and **`529/529`** benchmark coverage (`0` gaps, `523` exempt), and
    **`vml-no-libm`** (`16` source files, `0` leaks).
  - **Zero-OS-`libm` binary audits (`tools/policy/check_vml_no_libm.py --strict`):**
    - Release COFF `.rlib` (`default` `1,551,702 B` & `--no-default-features`
      `991,804 B`): **PASS** (`Seeds: 2 | Forbidden OS-libm hits: 0`).
    - Release PE64+PDB (`linearspan-bench.exe`): **PASS** (**`Seeds: 72 |
      Reachable: 317 | Forbidden OS-libm hits: 0`**, down from `3,421`
      pre-`#57`).
  - **Miri & zero-allocation proof:** `linearspan-vml` Miri
    `-Zmiri-strict-provenance` **4/4 PASS** (`x64 --lib` `33/33`,
    `zero_alloc_vml`, `AVX2+FMA --lib` `33/33`, `AVX-512+FMA --lib` `33/33`,
    `0` UB / `0` unsupported shims); `CountingAllocator == 0` verified across
    all `56` VML ops (`zero_alloc_vml`) and `#62` incremental append +
    `CertifiedMgs2Projector` (`projector_append_certified`).
  - **Tests & live oracles:** pure-safe no-SIMD **`1,116` passed / `0`
    failed**, workspace doctests **`153` passed / `0` failed**, publishable
    workspace **`1,187` passed / `0` failed** (`38/38` `linearspan
    --all-features --test public_api`); `--oracles` **ALL PASS** (`28/28` API
    coverage incl. `WeightedOrthogonalProjector` append `rel_err = 3.167e-16`
    `0`-ULP, `CertifiedMgs2Projector` `rel_err = 2.111e-16`
    `phi_q = 3.30e-16` `omega_r = 2.13e-1` `0`-ULP, `VML powi`
    `f64_max_ulp = 2`, `f32_max_ulp = 4.319`, `rescue = true`); `--scipy`
    **ALL PASS** (110/540-digit Decimal VML `< 1.0 ULP` + `powi_f64: 1,875` /
    `powi_f32: 1,860` `max_ulp_over_higham = 1.000`, Wave 4 exact rational +
    `1` incremental append + `5` certified MGS2 cases).
  - **`.text` size audit (`tools/policy/check_text_sizes.py --strict`):**
    **PASS** (`9,149/20,416` symbols, **`9,927.6 KiB`**, `+94.7 KiB` /
    `+0.96%` vs `0f3d0d1`, **`over_max = 0, warn = 11`**, max **`49.82 KiB`**
    / `51,014 B` unchanged).

### Issue #57 — Pure-Rust `powi_scalar_*_into` (`--bench-vml`, 1T vs `std::powi`)

| Workload (`powi_scalar_*_into`) | `n = 257` med (`Ge/s`, `ref/ls`) | `n = 4,096` med (`Ge/s`, `ref/ls`) | `n = 100,000` med (`Ge/s`, `ref/ls`) |
| --- | ---: | ---: | ---: |
| `f64 exp = -2` | `79.7 ns` (`3.23`, **39.86×**) | `987.5 ns` (`4.15`, **41.90×**) | `24.10 µs` (`4.15`, **42.46×**) |
| `f32 exp = -2` | `31.2 ns` (`8.22`, **53.15×**) | `362.5 ns` (`11.30`, **60.12×**) | `9.15 µs` (`10.93`, **60.89×**) |
| `f64 exp = 2` | `25.8 ns` (`9.97`, **99.79×**) | `500.0 ns` (`8.19`, **82.11×**) | `13.40 µs` (`7.46`, **94.11×**) |
| `f32 exp = 2` | `14.1 ns` (`18.28`, **95.44×**) | `162.5 ns` (`25.21`, **131.19×**) | `6.50 µs` (`15.38`, **81.88×**) |
| `f64 exp = 3` | `23.4 ns` (`10.97`, **110.13×**) | `531.2 ns` (`7.71`, **76.67×**) | `13.45 µs` (`7.43`, **74.94×**) |
| `f32 exp = 3` | `15.6 ns` (`16.45`, **86.80×**) | `162.5 ns` (`25.21`, **133.04×**) | `7.30 µs` (`13.70`, **72.35×**) |
| `f64 exp = 5` | `56.2 ns` (`4.57`, **45.21×**) | `812.5 ns` (`5.04`, **50.28×**) | `19.40 µs` (`5.15`, **52.18×**) |
| `f32 exp = 5` | `32.8 ns` (`7.83`, **40.74×**) | `337.5 ns` (`12.14`, **64.74×**) | `9.30 µs` (`10.75`, **56.73×**) |
| `f64 exp = 17` | `75.0 ns` (`3.43`, **33.92×**) | `1.00 µs` (`4.10`, **40.56×**) | `26.15 µs` (`3.82`, **38.21×**) |
| `f32 exp = 17` | `46.1 ns` (`5.58`, **29.24×**) | `437.5 ns` (`9.36`, **48.94×**) | `13.90 µs` (`7.19`, **39.23×**) |
| `f64 exp = -17` | `98.4 ns` (`2.61`, **26.10×**) | `1.49 µs` (`2.74`, **27.02×**) | `36.90 µs` (`2.71`, **27.10×**) |
| `f32 exp = -17` | `54.7 ns` (`4.70`, **24.46×**) | `650.0 ns` (`6.30`, **32.52×**) | `18.15 µs` (`5.51`, **28.69×**) |

- Aggregate `--bench-coverage` (`vml powi all 6 ops n=257`): **`906.2 ns`**
  (`900.0 ns` min) vs `16.02 µs` (`std-libm`) = **`17.67×`**.
- Existing Phase-1/2/3 VML non-regression check (`--bench-vml`, `n = 4,096 /
  100,000`): all kernels remained flat with zero regression (`exp_f64`
  `4.71× / 4.45×`, `pow_scalar_f32` `4.71× / 4.88×`, `sin_f64` `3.62× / 3.55×`,
  `sincos_f64` `5.05× / 5.26×`, `tanh_f64` `5.15× / 5.07×`, `erf_f64`
  `3.83× / 3.83×`, `erfc_f64` `3.20× / 3.16×`, `sincos_f32` `9.09× / 8.72×`,
  `tanh_f32` `9.58× / 9.78×`, `erfc_f32` `8.05× / 7.94×`).

### Issue #62 — Incremental Append & `CertifiedMgs2Projector` (`--bench-coverage` & `--bench-wave4`, 1T)

| Workload (`--bench-coverage`) | LinearSpan med (min) | Reference med (min) | Ratio (`ref / ls`) | Notes |
| --- | ---: | ---: | ---: | --- |
| `WeightedOrthogonalProjector K=8 append vs rebuild m=64` | **`4.13 µs`** (`4.12 µs`) | `18.77 µs` (`18.69 µs`) | **4.55×** | Incremental 1-col append vs full rebuild |
| `WeightedOrthogonalProjector K=8 append vs rebuild m=600` | **`27.00 µs`** (`26.48 µs`) | `112.54 µs` (`111.67 µs`) | **4.17×** | Incremental 1-col append vs full rebuild |
| `CertifiedMgs2Projector all 14 ops m=600 r=8` | **`739.95 µs`** (`736.00 µs`) | `28.73 µs` (`24.70 µs`) | `0.04×` | 14-op certified non-FMA DD/MGS2 + residual-bound bundle vs single baseline op |

- **Existing `WeightedOrthogonalProjector` non-regression (`--bench-wave4`,
  1T vs `faer 0.23.2`):** **20 / 20** workloads beat `faer 0.23.2`
  (**`1.10×–21.54×`**) with zero regression (`build+project m=2000 B=100 k=10`
  `199.20 µs` `9.33×`, `m=5000 B=200 k=12` `572.60 µs` `21.54×`, `build
  m=2000/5000` `200.95 / 528.95 µs` `1.52× / 1.58×`, `project_mat_into rhs=16`
  `79.60 / 216.70 µs` `1.56× / 1.51×`, `build_into+1rhs CM/RM m=512 k=1`
  `5.28 / 5.19 µs` `1.18× / 1.10×`, `build_into+16rhs CM/RM m=2000 k=8`
  `153.05 / 152.65 µs` `2.39× / 2.33×`).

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
python3 tools/bench/compare_benchmarks.py --strict --runs 3 target/measurements/full-*.tsv
python3 tools/bench/compare_benchmarks.py --strict --runs 5 target/measurements/small-2-*.tsv
python3 tools/bench/compare_benchmarks.py --strict --runs 5 target/measurements/small-8-*.tsv
# Additional v0.1.6 suites & .text symbol-size audit:
"$bin" --bench-wave4-tsv > target/measurements/wave4.tsv
"$bin" --bench-pipelines-tsv > target/measurements/pipelines.tsv
"$bin" --bench-fft-tsv > target/measurements/fft.tsv
"$bin" --bench-vml-tsv > target/measurements/vml.tsv
"$bin" --bench-validated-tsv > target/measurements/validated.tsv
"$bin" --bench-icache-tsv > target/measurements/icache.tsv
"$bin" --bench-micro-tsv > target/measurements/micro.tsv
python3 tools/policy/check_text_sizes.py --binary "$bin" --top 30 --warn-kib 40 --max-kib 64 --strict
python3 tools/policy/check_vml_no_libm.py --binary "$bin" --strict
```

The [comparison tool](../../../tools/bench/compare_benchmarks.py) checks each run against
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
