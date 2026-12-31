# linearspan-dense

Choose `Cholesky` for symmetric positive definite systems, `Lu` for general
nonsingular square systems and `ColPivQr` for least squares. These solvers
work with `f64`. Add `linearspan-core` alongside `linearspan-dense` for the
matrix and column types.

Fit a line through the points (0, 1), (1, 3) and (2, 5). The first column
represents the intercept and the second holds the predictor.

The example targets 0.1. For a source checkout, point each
dependency at the matching directory under `crates/`.

```toml
[dependencies]
linearspan-dense = "0.1"
linearspan-core = "0.1"
```

```rust
use linearspan_core::{ColRef, MatRef, Result};
use linearspan_dense::ColPivQr;

fn main() -> Result<()> {
    let design = MatRef::from_col_major_slice(&[1.0, 1.0, 1.0, 0.0, 1.0, 2.0], 3, 2)?;
    let y = ColRef::from_slice(&[1.0, 3.0, 5.0]);
    let qr = ColPivQr::factor_equilibrated(design)?;
    let beta = qr.solve_ls(y)?;
    assert!((beta[0] - 1.0).abs() < 1e-13);
    assert!((beta[1] - 2.0).abs() < 1e-13);
    Ok(())
}
```

## Refit a changing design

When only the response changes, reuse the same factor. When the design
changes at each step, retain the output buffer and the workspace instead.
The example fits two consecutive three-point windows.

```rust
use linearspan_core::{Col, Mat, Par, Result, Workspace};
use linearspan_dense::{ColPivQr, ColPivQrBuffer};

fn main() -> Result<()> {
    let design = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y = [1.0, 3.0, 5.0, 10.0];
    let mut storage = ColPivQrBuffer::default();
    let mut scratch = Workspace::new();
    let mut beta = Col::zeros(2);
    for (start, slope) in [2.0, 3.5].into_iter().enumerate() {
        let block = design.as_ref().subrows(start, 3)?;
        let rhs = linearspan_core::ColRef::from_slice(&y[start..start + 3]);
        let qr = ColPivQr::factor_equilibrated_into(
            block, None, Par::Seq, &mut storage, &mut scratch,
        )?;
        qr.solve_ls_into(rhs, beta.as_mut(), &mut scratch)?;
        assert!((beta[1] - slope).abs() < 1e-13);
    }
    Ok(())
}
```

Use `factor_into` when the caller already scales columns. Pass `Some(tol)`
for an explicit relative rank threshold. The same ownership pattern applies
to `SymEig::factor_into` with `SymEigBuffer` and `ThinSvd::factor_thin_into`
with `ThinSvdBuffer`. A result borrows its buffer, leaving the workspace free.
Clone the factor to retain it across the next window. Failed calls expose
no partial factor and the next call may reuse both buffers.

After warming each operation at a fixed shape, serial calls reuse heap
storage, including when a zero input is followed by a dense matrix.
Changing shape or parallelism can grow storage. A parallel runtime may
also allocate when accepting work from an external thread.

For a series of parallel fits, enter `Par::with_batch` once. Pass its
token to `ColPivQr::factor_into`, `ColPivQr::factor_equilibrated_into`,
`SymEig::factor_into`, `ThinSvd::factor_thin_into`, `Lu::factor_in_place`
or `Cholesky::factor_in_place` in the loop. The token supports repeated
calls with the same partition budget. Use `Par::Seq` for fits inside
an existing outer parallel loop.

## Solve a square system with very different scales

Use `EquilibratedCholesky` for a symmetric positive definite system or
`EquilibratedLu` for a general nonsingular system. Both choose powers of
two from the matrix, solve in scaled coordinates and return the answer
in the original units. Factorization returns `Error::NumericalInstability`
if scaling would discard any bits of a matrix entry.

For example, the two equations below use different units. Checking just
the norm of the residual could miss a completely wrong second component.

```rust
use linearspan_core::{Col, MatRef, Result};
use linearspan_dense::EquilibratedLu;

fn main() -> Result<()> {
    let h = 2_f64.powi(900);
    let t = 2_f64.powi(-900);
    let a = [h, h, 0., t];
    let lu = EquilibratedLu::factor(MatRef::from_row_major_slice(&a, 2, 2)?)?;
    let b = Col::from_slice(&[3. * h, 2. * t]);
    let x = lu.solve(b.as_ref())?;
    assert_eq!(x.as_slice(), &[1., 2.]);
    Ok(())
}
```

Reuse the factor for subsequent right-hand sides. Call `solve_into` for
one column or `solve_mat_into` for a block. A solution that overflows or
rounds entirely to zero for a nonzero right-hand side returns an error.
An individual entry can still round to zero at the final scale.

## Fit nearly dependent columns with noisy observations

Use `ThinSvd::solve_ls_refined_into` when coefficient accuracy justifies
the extra residual and gradient evaluations. Pass all responses as
columns. This call factors the design once and may take up to four
corrections per response. If the design is wide or numerically deficient,
it keeps the minimum-norm solution at the requested tolerance.

```rust
use linearspan_core::{MatRef, Mat, Par, Result, Workspace};
use linearspan_dense::{ThinSvd, ThinSvdBuffer};

fn main() -> Result<()> {
    let h = 2.0_f64.powi(-32);
    let a = [1., 1., 1., 1. - h, 1., 1. + h];
    let b = [3. + h, 0., 3. - h];
    let mut beta = Mat::zeros(2, 1);
    let mut buf = ThinSvdBuffer::default();
    let mut ws = Workspace::new();
    ThinSvd::solve_ls_refined_into(
        MatRef::from_col_major_slice(&a, 3, 2)?,
        MatRef::from_col_major_slice(&b, 3, 1)?,
        None, beta.as_mut(), Par::Seq, &mut buf, &mut ws,
    )?;
    // The observation noise [1, -2, 1] is orthogonal to both columns.
    assert!((beta[(0, 0)] - 3.).abs() < 1e-11);
    assert!((beta[(1, 0)] + 1.).abs() < 1e-11);
    Ok(())
}
```

This check concerns the supplied binary64 matrix. When constructing a
polynomial design, rounding the powers can already change the optimal
coefficients. For an unchanged factor and many right-hand sides, use
`ThinSvd::solve_ls_mat_into` to skip the extra passes over the design.

## Low-rank Woodbury solves and weighted orthogonal projection

For structured `N × N` SPD systems `D + α BᵀB` (`factor_low_rank_plus_diag`)
or `D + U M Uᵀ` (`factor_general`) with `r ≪ N`, `LowRankWoodbury` factors in
`O(N r² + r³)` time without allocating an `N × N` dense matrix and computes
exact `log_det()`. For weighted orthogonal complement projections onto
`(E + span(X))⊥_W`, `WeightedOrthogonalProjector` (and zero-allocation
`WeightedOrthogonalProjectorView`, `build_full_rank[_into]`,
`project_mat_in_place_with_frame`) combines a compact `IndicatorSubspace`
(`None`, `Constant`, or `Partition`) with a `W`-orthonormal basis for
`(I - P_E) X` without materializing `[E, X]`.

```rust
use linearspan_core::{Mat, MatRef, Result, Workspace};
use linearspan_dense::{IndicatorSubspace, LowRankWoodbury, WeightedOrthogonalProjector};

fn main() -> Result<()> {
    // Solve (diag(2, 2, 2) + b^T b) x = y where b = [1, 1, 1].
    let b = MatRef::from_row_major_slice(&[1.0, 1.0, 1.0], 1, 3)?;
    let w = LowRankWoodbury::factor_low_rank_plus_diag(1.0, b, &[2.0, 2.0, 2.0])?;
    let mut rhs = [5.0, 5.0, 5.0];
    let mut ws = Workspace::new();
    w.solve_in_place(&mut rhs, &mut ws)?;
    for &v in &rhs {
        assert!((v - 1.0).abs() < 1e-13);
    }
    assert!((w.log_det() - 20.0_f64.ln()).abs() < 1e-13);

    // Project onto the orthogonal complement of a two-block indicator partition.
    let empty_cols = MatRef::from_col_major_slice(&[], 4, 0)?;
    let proj = WeightedOrthogonalProjector::build(
        4,
        IndicatorSubspace::Partition {
            block_ids: &[0, 0, 1, 1],
            num_blocks: 2,
        },
        None,
        empty_cols,
        None,
    )?;
    let mut y = [1.0, 3.0, 10.0, 14.0];
    proj.project_in_place(&mut y, &mut ws)?;
    assert!((y[0] + 1.0).abs() < 1e-14 && (y[1] - 1.0).abs() < 1e-14);
    assert!((y[2] + 2.0).abs() < 1e-14 && (y[3] - 2.0).abs() < 1e-14);

    let mut ym = Mat::from_col_major_slice(&[1.0, 3.0, 10.0, 14.0], 4, 1)?;
    proj.project_mat_in_place_with_frame(ym.as_mut(), ws.scope())?;
    assert!((ym[(0, 0)] + 1.0).abs() < 1e-14 && (ym[(3, 0)] - 2.0).abs() < 1e-14);
    Ok(())
}
```

### Incremental basis append and strict non-FMA certified MGS2

For sequential basis expansion without $O(K^3 m)$ rebuilds, reserve basis
column capacity once with `WeightedOrthogonalProjector::with_capacity` and
append columns one at a time in $O(m \cdot r)$ time via `append_col_in_place`
or `append_col_in_place_with_frame` (sized by `append_col_workspace_bytes`),
reusing the same allocation across loops via $O(1)$ `reset()` with `0` heap
allocations and `0`-ULP bitwise parity against batch `build`.

When cross-ISA / cross-OS bit-reproducibility without FMA contraction or
explicit a-posteriori residual bounds are required, use the sibling
`CertifiedMgs2Projector` and `Mgs2ColStatus` types. `CertifiedMgs2Projector`
runs strict non-FMA IEEE-754 unconditional 2-pass weighted MGS2 with exact
power-of-two equilibration, reports `Mgs2ColStatus::Accepted` or
`Mgs2ColStatus::RankDeficient` per column, maintains incremental certification
metadata (`r_factor`, `r_inv_factor`, `r_inv_norm_bound`,
`orthogonality_defect` via pure non-FMA `Dot2`, and per-row
`row_leverage_sq`), and computes non-asymptotic componentwise residual error
bounds via `project_certified`, `project_certified_in_place`, and
`project_certified_in_place_with_frame` with zero heap allocations on a
pre-sized `Workspace`.

## Values-only spectra and generalized eigenproblems

When eigenvectors or singular vectors are not needed, use the values-only
entry points `SymEig::eigenvalues_only` / `eigenvalues_only_into` and
`ThinSvd::singular_values_only` / `singular_values_only_into` to skip basis
accumulation. For `Av = λBv` with symmetric `A` and SPD `B`, `GenSymEig` uses
blocked triangular reductions.

```rust
use linearspan_core::{MatRef, Result};
use linearspan_dense::{SymEig, ThinSvd};

fn main() -> Result<()> {
    let a = MatRef::from_row_major_slice(&[3.0, 1.0, 1.0, 3.0], 2, 2)?;
    let evals = SymEig::eigenvalues_only(a)?;
    let svals = ThinSvd::singular_values_only(a)?;
    assert!((evals[0] - 2.0).abs() < 1e-13 && (evals[1] - 4.0).abs() < 1e-13);
    assert!((svals[0] - 4.0).abs() < 1e-13 && (svals[1] - 2.0).abs() < 1e-13);
    Ok(())
}
```

For full decompositions use `ThinSvd`, `SymEig`, `GenSymEig` or `RealSchur`.

## Cholesky rank-1 updates and randomized truncated decompositions

Update or downdate a lower-triangular Cholesky factor in place via
`Cholesky::rank1_update_in_place` / `Cholesky::rank1_downdate_in_place` or the
standalone `cholesky_rank1_update_in_place` / `cholesky_rank1_downdate_in_place`
functions (with `Workspace` sized by `cholesky_rank1_workspace_bytes`). Both
read and write strictly the lower triangle (`i >= j`) with zero heap
allocations; downdates certify positive definiteness before mutating `L`,
failing closed with `Error::NotPositiveDefinite` and zero mutated bytes when
`L L^T - alpha x x^T` ceases to be positive definite.

For truncated leading singular triplets or largest-magnitude symmetric
eigenpairs, `RandomizedSvd` (with `RandomizedSvdBuffer`) and `RandomizedSymEig`
(with `RandomizedSymEigBuffer`) run QR-stabilized subspace iteration using a
stateless `Philox4x32-10` + Algorithm AS 241 standard normal test matrix with
extreme-scale binary equilibration, guaranteeing `0`-ULP `1T == NT` determinism
across `Par::Seq`, `Par::Auto`, and `Par::Threads(k)` and zero heap allocations
after warm-up via `factor_into`.

```rust
use linearspan_core::{ColRef, Mat, MatRef, Par, Result, Workspace};
use linearspan_dense::{
    Cholesky, RandomizedSvd, RandomizedSvdBuffer, RandomizedSymEig,
    cholesky_rank1_workspace_bytes,
};

fn main() -> Result<()> {
    // In-place Cholesky rank-1 update and fail-closed downdate.
    let a = MatRef::from_row_major_slice(&[4.0, 1.0, 1.0, 3.0], 2, 2)?;
    let mut chol = Cholesky::factor(a)?;
    let v = [1.0, 2.0];
    let mut ws = Workspace::with_capacity_bytes(cholesky_rank1_workspace_bytes(2)?)?;
    chol.rank1_update_in_place(ColRef::from_slice(&v), 1.0, &mut ws)?;
    chol.rank1_downdate_in_place(ColRef::from_slice(&v), 1.0, &mut ws)?;
    assert!((chol.lower_factor()[(0, 0)] - 2.0).abs() < 1e-13);

    // Deterministic truncated randomized SVD and symmetric EVD.
    let diag = Mat::from_fn(4, 4, |i, j| if i == j { (4 - i) as f64 } else { 0.0 });
    let mut buf = RandomizedSvdBuffer::new();
    let rsvd = RandomizedSvd::factor_into(
        diag.as_ref(), 2, 2, 1, 42, Par::Seq, &mut buf, &mut ws,
    )?;
    assert!((rsvd.singular_values()[0] - 4.0).abs() < 1e-12);
    assert!((rsvd.singular_values()[1] - 3.0).abs() < 1e-12);

    let reig = RandomizedSymEig::factor(diag.as_ref(), 2, 2, 1, 42)?;
    assert!((reig.eigenvalues()[0] - 4.0).abs() < 1e-12);
    assert!((reig.eigenvalues()[1] - 3.0).abs() < 1e-12);
    Ok(())
}
```

The `matrix_eq` module includes discrete Lyapunov and Sylvester solvers.
The default `simd` and optional `rayon` features forward to BLAS.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
