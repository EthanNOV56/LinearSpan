# Changelog

## Unreleased

### Numerical behavior

- QR updates trailing column norms even when the reflector is the identity.
  A column separation check guards the unpivoted path on ill-conditioned
  triangular designs. See [numerical decisions](docs/NUMERICS.md).
- Lyapunov symmetry testing preserves small asymmetric right-hand sides.
  Jacobi-PCG verifies the returned solution when unscaling rounds it.
- Equilibrated, full-column-rank QR can apply one residual correction to
  nearly consistent systems. It retains the scaled design when scaling is
  reversible and accepts a correction only when the residual norm decreases.
  This costs up to one additional matrix of persistent storage.
- Equilibrated QR checks that shrinking a right-hand side preserves
  subnormal bits. This prevents silent errors when one column of right-hand
  sides spans the smallest subnormal through the largest binary exponent.
- Bidiagonal SVD handles a clustered spectrum that previously exhausted
  the iteration budget. The convergence tolerance is unchanged.
- Scalar and AVX2 BLAS kernels share the reduction order tested by the
  differential suite. Disable default features for scalar builds.

### API

- `CsrStorage` validates offsets, lengths and column order while preserving
  dataset markers. `CsrView` and `CsrMat` require finite values for arithmetic.
  `spmm_csr_view_into` accepts independent input and output strides.
- `MatRef::as_storage_slice` exposes the physical span of a view, including
  interior gaps. `AlignedVec::pop` transfers ownership of the final element.
- **Pre-release API change.** Pass a shared `Workspace` to `solve_spd_cg_into`
  in place of `PcgScratch`. For preallocation use
  `Workspace::with_capacity_bytes(pcg_workspace_bytes(n)?)?`.
  The same arena can serve `banded_spd_trace_ainv_b_with_workspace`.
  Sparse output buffers report capacity overflow as a typed error.

### Performance and verification

- Compact WY updates process multiple right-hand sides together and use two
  temporary panel buffers. The Lyapunov solver reuses GEMM scratch.
- Sparse Cholesky shares row indices across groups of up to four columns.
  Rounding can change in the last few bits. Sensitive pivots trigger a
  second pass with fused updates.
- Direct AVX2/FMA matrix products keep an 8-by-4 output tile in registers.
  Column-major Cholesky factors a tall panel in one pass.
- Blocked LU stages the solved panel and updates the entire trailing matrix
  with one GEMM. The temporary panel grows with the remaining matrix width.
  `blas3::gemm_workspace_bytes` and `blas3::gemm_into_with_frame` let a
  caller reserve GEMM scratch beside a live panel.
- The benchmark CLI separates owned and reusable operations. Run
  `just bench --oracles` for NIST and faer and `just bench --scipy` for
  independent NumPy and SciPy checks.
- Export unrounded median and minimum times with `--bench-tsv` or
  `--bench-small-tsv`. Compare repeated runs with `tools/compare_benchmarks.py`.
- See [measurements](docs/benchmarks.md) and
  [release criteria](docs/developer/release-readiness.md) for open work.
