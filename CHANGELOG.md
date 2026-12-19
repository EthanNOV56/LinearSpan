# Changelog

## 0.1.2 — 2026-12-19

- [GEMM and tensor products](https://github.com/EthanNOV56/LinearSpan/issues/3)
  report `Error::NumericalInstability` for results outside the binary64
  range. GEMM retries extreme inputs with exact accumulation, so
  overflowing terms that cancel can still yield a finite result.
- [Interleaved sums](https://github.com/EthanNOV56/LinearSpan/issues/4)
  can use `NeumaierSum` per group. A `None` result from `finish()` requests
  replay of that group's terms through `ExactAccumulator`.
- [LU factors](https://github.com/EthanNOV56/LinearSpan/issues/5) cache
  the exact sum of pivot logarithms and determinant sign on first use.
- [Banded Cholesky](https://github.com/EthanNOV56/LinearSpan/issues/6)
  offers optional `solve_refined_into` with the original bands and
  reusable scratch. Existing solves keep their cost and rounding order.
  Pentadiagonal pivot checks now use the two adjacent factor entries.
- [Small GEMM](https://github.com/EthanNOV56/LinearSpan/issues/7) uses
  direct checked kernels for compact square overwrites of orders 1–3.
  In [local measurements](docs/developer/verification/benchmarks.md#kernel-latency-in-012),
  reused calls took 61–80% less time at these orders. With the additional
  range checks, order 8 took 17% longer. The LU cache also adds 24 bytes
  per factor on the measured target and makes the first read 7% slower.

## 0.1.1 — 2026-12-19

- [AlignedVec::try_resize](https://github.com/EthanNOV56/LinearSpan/issues/1)
  fills new entries with a caller-supplied value, retains capacity on shrink
  and leaves the vector unchanged if buffer allocation fails.
- [Short f64 dot products](https://github.com/EthanNOV56/LinearSpan/issues/2)
  can inline the SIMD kernel across crates when the build targets AVX2 and
  FMA. Portable builds keep runtime dispatch and the same summation order.
- [GitHub Actions](.github/workflows/ci.yml) runs the workspace checks,
  scalar tests, short dot regression on supported CPUs and both Miri suites.

## 0.1.0 — 2026-12-19

### Upgrading from 0.0.1

The entry point remains `linearspan::l2_norm(&[f64]) -> f64`. Empty
slices return zero. NaN takes precedence over infinity. Finite inputs
can give different last bits. The norm now uses compensated summation
and [direct rounding at extreme scales](docs/developer/architecture/numerics.md#rounding-norms-at-extreme-scales)
in place of repeated `hypot` calls.

LinearSpan requires Rust 1.88 or later. The default build includes
dense and sparse solvers and runtime SIMD dispatch. Disable default
features for the scalar core and BLAS. Enable solver features independently
as needed. Rayon and Serde are opt-in. See [Cargo features](README.md#cargo-features).

### What you can do

- Borrow row-major, column-major and strided matrices with `MatRef` and
  `MatMut`. Use `Mat` and `Col` for owned storage. Keep a `Workspace` and
  reuse output buffers for repeated [matrix operations](docs/user-guide/storage.md).
- Multiply matrices and vectors, build symmetric Gram matrices, apply
  triangular solves and work with Householder reflectors through `linearspan::blas`.
- [Choose a solver](docs/user-guide/README.md#choose-a-solver) for
  square systems, least squares, symmetric eigenproblems, real Schur
  form and matrix equations. Cholesky, LU, pivoted QR and thin SVD
  factors can serve multiple right-hand sides.
- For [rank-deficient least squares](docs/user-guide/least-squares.md),
  choose the required solution convention. `ThinSvd` returns a
  minimum-norm solution for the retained singular directions. Its
  optional refinement uses the original design and accepts only steps
  that reduce the squared residual.
- Work with CSR and CSC storage, sparse Cholesky, Jacobi-preconditioned
  conjugate gradients, banded SPD solves and Takahashi traces.
  [Sparse input conventions](docs/user-guide/storage.md#sparse-inputs)
  describe when both triangles are required.
- Reuse `ColPivQrBuffer`, `ThinSvdBuffer` and `SymEigBuffer`. Use
  `Par::with_batch` to enter a Rayon pool once for repeated calls.

### Numerical behavior

- The public `dot` uses a [fixed reduction tree](docs/developer/architecture/numerics.md#when-a-long-dot-product-needs-an-exact-sum)
  for 512 or more terms and retries severe cancellation exactly. Ordered
  solver reductions keep their own arithmetic. Scalar and SIMD matrix
  products round at the same depth boundaries.
- `gemv_into` and `gemv_t_into` check active inputs before committing
  results. An exact zero in the input vector masks the corresponding
  matrix terms. An intermediate product that rounds to zero does not
  mask an active term. Range errors leave the destination unchanged.
- Equilibrated LU and Cholesky and [thin SVD solves](docs/developer/architecture/numerics.md#how-a-nonzero-scale-can-still-lose-a-mode)
  preserve separate exponents when a common scale could erase a
  component. The SVD solve also checks for cancellation in both projections.
- Sensitive Cholesky pivots, tiny singular values and clustered spectra
  have dedicated checks. See the [numerical guide](docs/developer/architecture/numerics.md)
  for their assumptions, limits and regression cases.

### Verification

The [measurement report](docs/developer/verification/benchmarks.md)
separates numerical validation, strict timing wins and the 0.1.0
performance limit. It covers Rust, NumPy, SciPy, Eigen and CHOLMOD
comparisons in the private benchmark runner. The [roadmap](docs/developer/roadmap.md#after-010)
lists remaining gaps.

## 0.0.1 — 2026-12-17

- Introduced the Euclidean norm of a real vector with `l2_norm`.
