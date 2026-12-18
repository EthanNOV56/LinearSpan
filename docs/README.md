# LinearSpan documentation

## Use the library

Start with the [user guide](user-guide/README.md). The examples use the
`linearspan` crate and return `Result` so input and numerical errors reach
your application.

| I want to… | Start here |
| --- | --- |
| Solve my first system | [Local setup and a two-variable solve](../README.md#solve-a-linear-system) |
| Choose between LU, Cholesky, QR and SVD | [Choose a solver](user-guide/README.md#choose-a-solver) |
| Decide what a rank-deficient fit should return | [Least squares with dependent columns](user-guide/least-squares.md) |
| Borrow existing buffers or reduce allocations | [Layouts and reuse](user-guide/storage.md) |
| Pick a triangle convention or handle a failed solve | [Sparse inputs](user-guide/storage.md#sparse-inputs) and [errors](user-guide/README.md#when-a-solve-fails) |

## Develop or evaluate LinearSpan

The [developer guide](developer/README.md) links the code, specifications
and verification commands.

| I want to… | Start here |
| --- | --- |
| Check a mathematical assumption | [Numerical decisions, derivations and counterexamples](NUMERICS.md) |
| Change a kernel or a solver | [Architecture](ARCHITECTURE.md) and [crate contracts](developer/README.md#change-the-implementation) |
| Reproduce a correctness or speed claim | [Test origins](developer/upstream-regressions.md) and [measurements](benchmarks.md) |
| Assess the first release | [0.1.0 acceptance criteria](developer/release-readiness.md) |
| Explore later capabilities | [Post-0.1.0 roadmap](ROADMAP.md) |
