# Multi-operator composition and workspace reuse

[User guide](README.md) · [Layouts and reuse](storage.md) · [Least squares](least-squares.md)

Real numerical pipelines rarely call a single decomposition in isolation—they
chain weighted Gram products, Cholesky or LU factorizations, triangular solves,
low-rank Woodbury updates, and orthogonal projections inside iterative loops or
outer-parallel loops. LinearSpan is designed so every stage in a sequential
pipeline shares one 64-byte-aligned `Workspace` without per-iteration heap
allocations.

## Share one `Workspace` across sequential stages

Allocate one `Workspace` and the output buffers before entering the loop. On
the first iteration, the workspace grows to the high-water mark required by the
largest stage. Every subsequent iteration at fixed dimensions and thread budget
performs zero heap allocations.

The example below chains `blas::gram_xtwx_into`, `Cholesky::factor_in_place`,
and triangular solves (`trsv_lower_in_place` / `trsv_lower_t_in_place`) across
multiple weight updates using a single `Workspace`.

```rust
use linearspan::{Cholesky, Mat, MatRef, Par, Result, Workspace, blas};

fn main() -> Result<()> {
    let x = MatRef::from_col_major_slice(&[1.0, 1.0, 1.0, 0.0, 1.0, 2.0], 3, 2)?;
    let mut gram = Mat::try_zeros(2, 2)?;
    let mut ws = Workspace::new();

    for weights in [[1.0, 1.0, 1.0], [2.0, 1.0, 2.0]] {
        // Stage 1: form X^T W X in place.
        blas::gram_xtwx_into(gram.as_mut(), x, &weights, Par::Seq, &mut ws)?;

        // Stage 2: Cholesky factorization in the same matrix and workspace.
        Cholesky::factor_in_place(gram.as_mut(), Par::Seq, &mut ws)?;

        // Stage 3: solve (X^T W X) z = rhs via forward and backward substitution.
        let mut rhs = [1.0, 1.0];
        blas::trsv_lower_in_place(gram.as_ref(), &mut rhs)?;
        blas::trsv_lower_t_in_place(gram.as_ref(), &mut rhs)?;
        assert!(rhs[0].is_finite() && rhs[1].is_finite());
    }
    Ok(())
}
```

The same pattern applies when combining `LowRankWoodbury::solve_in_place` /
`solve_mat_into`, `WeightedOrthogonalProjector::project_in_place` /
`project_mat_into`, `blas::gemmt_lower_into`, and `SparseCholesky::refactor_into`
/ `solve_mat_into`: pass `&mut ws` to each stage in turn.

## Pair `Workspace` with reusable factor buffers

When a decomposition produces an owned factor whose shape repeats across
iterations, pair the shared `Workspace` with the factor's reusable storage type:

| Decomposition | Reusable factor buffer | Workspace-taking entry point |
| --- | --- | --- |
| Column-pivoted QR | `ColPivQrBuffer` | `ColPivQr::factor_into` / `factor_equilibrated_into` |
| Unpivoted QR | `UnpivotedQrBuffer` | `UnpivotedQr::factor_into` |
| Symmetric eigensystem | `SymEigBuffer` | `SymEig::factor_into` (or `eigenvalues_only_into`) |
| Thin SVD | `ThinSvdBuffer` | `ThinSvd::factor_thin_into` (or `singular_values_only_into`) |
| Sparse SPD Cholesky | `SymbolicSparseCholesky` + `SparseCholesky` | `SparseCholesky::refactor_into` + `solve_mat_into` |

## Outer parallelism (`Par::Seq`) vs inner batches (`Par::with_batch`)

Choose one level of parallelism:

- **Outer parallel loop (recommended for many independent subproblems).**
  Keep one `Workspace` per worker thread (for example via Rayon's
  `map_init(Workspace::new, ...)` or `for_each_init`) and pass **`Par::Seq`**
  to every BLAS and solver call inside the worker. This eliminates nested
  thread-pool contention and gives deterministic `Par::Seq` arithmetic per
  subproblem.
- **Inner parallel batch (recommended for a sequence of large single problems).**
  Enable the `rayon` feature and wrap the loop in
  [`Par::with_batch`](../../crates/linearspan-blas/README.md#repeat-products-in-one-batch),
  passing its `Execution` token to each workspace-taking call so the calling
  thread enters the pool once.
- **Convenience owned APIs and bounded TLS scratch.**
  Owned entry points (`Cholesky::factor`, `Lu::factor`, `SparseCholesky::factor`,
  etc.) internally borrow from a shared per-thread `Workspace` pool capped at
  16 MiB per thread in `linearspan-core`. That keeps memory bounded under outer
  parallelism, while explicit `*_into` / `*_in_place` calls with a caller-owned
  `Workspace` give zero-allocation control and avoid allocating output matrices
  on every iteration.

## Measured composition impact

In the [2026-12-26 verification snapshot](../developer/verification/snapshots/2026-12-26_2e254fca682f_x86_64/summary.md)
(`Intel Core Ultra 9 285H`, `x86_64` AVX2+FMA, commit `2e254fca682f`,
`--bench-pipelines-tsv`), shared-`Workspace` multi-operator loops measured:

- `iter_gram_chol_solve` (`20×`, `10,000 × 32`, 1T): `5.931 ms` — **`1.52×`**
  faster than `faer 0.23.2` (`9.010 ms`) and **`1.20×`** faster than owned
  per-iteration allocation (`6.981 ms`).
- `woodbury_projector_loop` (`10×`, `4,000`, `r=32`, `B=100`, `k=10`, 1T):
  `325.9 µs` — **`2.45×`** faster than `faer 0.23.2` (`797.2 µs`).
- `outer_4t_mixed_solvers` (`4T × 10`, outer Rayon + per-worker `Workspace` +
  `Par::Seq`): `5.689 ms` — **`1.47×`** faster than `faer 0.23.2` (`8.379 ms`),
  **`1.32×`** faster than owned allocation, and **`3.60×`** faster than 1T
  serial, with a `+1.92 MiB` (`1,968 KiB`) 4-thread burst `VmHWM` delta
  (process peak RSS `31.9 MiB`).

See [benchmarks.md](../developer/verification/benchmarks.md) for the full
methodology and reproduction commands.
