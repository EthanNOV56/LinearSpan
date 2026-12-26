# LinearSpan documentation

| Audience | Guide |
| --- | --- |
| Rust developers using LinearSpan in an application | [User guide](user-guide/README.md) |
| Numerical reviewers, contributors and release maintainers | [Developer guide](developer/README.md) |

## Use the library

| I want to… | Start here |
| --- | --- |
| Solve my first system | [Installation and a two-variable solve](../README.md#solve-a-linear-system) |
| Choose between LU, Cholesky, QR and SVD | [Choose a solver](user-guide/README.md#choose-a-solver) |
| Decide what a rank-deficient fit should return | [Least squares with dependent columns](user-guide/least-squares.md) |
| Borrow existing buffers or reduce allocations | [Layouts and reuse](user-guide/storage.md) |
| Chain solvers with zero-allocation `Workspace` reuse or outer parallelism | [Multi-operator composition](user-guide/composition.md) |
| Pick a triangle convention or handle a failed solve | [Sparse inputs](user-guide/storage.md#sparse-inputs) and [errors](user-guide/README.md#when-a-solve-fails) |
| Report a numerical or performance issue | [What to include](user-guide/README.md#report-a-problem) |

## Evaluate or contribute to LinearSpan

| I want to… | Start here |
| --- | --- |
| Check a mathematical assumption | [Numerical decisions, derivations and counterexamples](developer/architecture/numerics.md) |
| Change a kernel or a solver | [Architecture](developer/architecture/overview.md) and [crate contracts](developer/README.md#change-the-implementation) |
| Reproduce a correctness or speed claim | [Test origins](developer/verification/upstream-regressions.md) and [measurements](developer/verification/benchmarks.md) |
| Assess the first release | [0.1.0 acceptance criteria](developer/release-readiness.md) |
| Explore later capabilities | [Post-0.1.0 roadmap](developer/roadmap.md) |
