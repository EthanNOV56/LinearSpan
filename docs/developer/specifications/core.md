# Specification: `linearspan-core` (Layer 0)

- **Layer:** L0 (`zero_workspace_deps`, `no_build_rs`, zero mandatory external deps)
- **Safety:** `#![deny(unsafe_code)]`; scoped `#[allow(unsafe_code, reason = "...")]` permitted **only** in allowlisted `src/arena/aligned_vec.rs` (Miri strict-provenance gated).
- **Optional features (all default OFF):**
  - `rayon` — enables `Par::Auto` / `Par::Threads` Rayon dispatch with outer-Rayon nesting detection.
  - `serde` — enables validated `Serialize`/`Deserialize` on `Mat<f64>`.

---

## 1. Caller-First API Surface

| Module / Type | Contract & Key Methods | Concrete Downstream Callers |
| :--- | :--- | :--- |
| `error::{Error, Result}` | Non-panicking typed errors (`InvalidInput`, `DimensionMismatch`, `NonFiniteInput`, `SingularMatrix`, `NotPositiveDefinite`, `ConvergenceFailure`, `NumericalInstability`, `AllocationFailed`). | All crates; `so-linalg` (`SoError` mapping), `alfars-risk`/`book`/`expr`, `arborsum-core` (`ArborError` mapping). |
| `scalar::{Float, Complex64}` | Sealed `Float` (`f32`, `f64`); zero-dep `Complex64 { re, im }` with Smith overflow-safe division & `hypot` modulus. | `arborsum-core/src/dataset/views.rs` (`FloatElement`), `so-tsa/src/var.rs` (companion eigenvalues). |
| `layout::Layout` | `Layout::{ColMajor, RowMajor}`. | `so-linalg/src/view.rs`, `alfars-risk`, `alfars-expr`, `arborsum-core`. |
| `par::{Par, ParallelExecutor, auto_gemm_par, auto_factor_par}` | `Par::{Seq, Auto, Threads(usize)}` with `partition_budget()` shared by scratch sizing and chunk dispatch, outer-Rayon guard (`in_outer_rayon_worker()`); `u128` FLOP thresholds; 1-method `ParallelExecutor` hook (`par_for_each_chunk`) for custom pools without `rayon`. | `so-linalg/src/lib.rs`, `alfars-risk/src/spectral.rs` (`Par::Seq`), `arborsum-core/src/parallel/pool.rs`. |
| `Par::with_batch` and `Execution<'batch>` | Reuse one pool entry for repeated BLAS products and dense factorizations. The token carries the partition budget, stays on its originating thread and expires at the end of the closure. An outer worker, a sequential policy or a build without Rayon yields sequential execution. | StatOxide rolling fits, alfa.rs risk updates. |
| `arena::{AlignedVec, Workspace}` | `AlignedVec<T, const ALIGN: usize = 64>` with fallible `try_with_capacity` / `try_zeroed` / `try_reserve` / `try_resize` / `try_resize_with` / `try_shrink_to_fit` (strict provenance, unwind-safe growth, non-`Clone` `Drop` support, `dealloc` on shrink-to-zero); reusable 64B-aligned bump `Workspace` with `preallocate`, `reset`, and typed slice checkout (`0` allocs in hot loops). Signed `i64` scratch holds the radix digits of exact leading minors in the [symmetric eigensolver](dense.md). | `arborsum-core/src/arena/aligned_vec.rs`, `alfars-expr/src/numerics/qr.rs`, `alfars-book/src/erc.rs`, `so-optim`, `so-bayes`. |
| `mat::{MatRef, MatMut, Mat, RowIter, ColIter}` | Non-layout-generic strided views (`nrows`, `ncols`, `row_stride`, `col_stride`; `MatRef: Send + Sync`, `MatMut: Send`). Zero-copy `from_col_major_slice`, `from_row_major_slice`, `from_strided_slice`, `transpose()`, `submatrix()`, `subrows()`, `subcols()`, `row()`, `col()`, `const fn` `try_as_col_major_slice()`, `try_as_row_major_slice()`, `try_strided_col_major()`, `try_strided_row_major()`, plus `const fn` `rows_iter()` / `cols_iter()` yielding `RowIter` / `ColIter` (`Iterator`, `DoubleEndedIterator`, `ExactSizeIterator`, `FusedIterator`, `Clone`, `Debug`) across arbitrary unpadded strided views. Dual-layout owned `Mat<T>`: defaults to 64B-aligned `ColMajor` (`zeros`, `from_fn`, `identity`), plus zero-copy `RowMajor` (`zeros_row_major`, `from_row_major_vec`, `into_vec`). | `so-linalg` + 18 `so-*` crates, `so-py/src/numpy_bridge.rs`, `alfars-risk`, `alfars-expr` (optional `ndarray::Array2` replacement), `arborsum-core/src/dataset/views.rs`. |
| `Mat::try_from_fn_with_par` | Build a 64-byte aligned column-major matrix by writing independent entries once in unspecified order. Validate dimensions and allocation before invoking the initializer. Accept a policy or a batch token. | `Lu::factor_with_par` folds row ordering into the owned input copy. |
| `vec::{ColRef, ColMut, Col}` | Lightweight 1D vector views/owned column with zero-copy conversions from `&[T]` to `ColRef` and from `&mut [T]` to `ColMut` for regression and Newton solve buffers. | `so-formula`, `so-survival`, `so-linalg` (`col_ref_from_slice`, `col_to_vec`). |
| `validate` | `validate_finite_slice`, `validate_finite_slice_named`, `validate_finite_slice_f32`, `validate_finite_slice_f32_named` (earliest non-finite index), `validate_finite_mat` (deterministic earliest linear offset), `validate_non_empty_mat`, `validate_square_mat`, `check_slice_shape` (overflow-safe `checked_mul`). | All `so-linalg` solvers, `alfars-risk`, `alfars-book`, `arborsum-core/src/tree/predict.rs`. |
| `norm::{pow2_exponent, scale_by_pow2_exp}` | Integer exponent of the magnitude, including subnormals, with exponent 0 for zero or non-finite inputs. Apply a signed binary shift in one rounding. Check representability at solver boundaries. | Dense QR, SVD, SymEig, LU and sparse SPD solvers share exponent arithmetic for StatOxide regression and risk models. |
| `norm::{l2_norm, L2NormAccumulator, inf_norm, l1_norm, l2_diff_norm, linf_diff_norm, weighted_l2_norm, mat_max_abs, max_asymmetry, exact_pow2_scale, frobenius_norm}` | Extract the power of two for normal and subnormal values. Compute vector and strided matrix norms with compensated sums at ordinary scales and [single rounding at extreme scales](../architecture/numerics.md#rounding-norms-at-extreme-scales). Streaming `Copy` `L2NormAccumulator` (`dlassq`-style scaled double-double sum-of-squares with associative `merge`), total `inf_norm` / `l1_norm` (`NaN > ±Inf` priority), and fail-closed `l2_diff_norm`, `linf_diff_norm`, `weighted_l2_norm`, `mat_max_abs`, and `max_asymmetry` (all zero-allocation, overflow/underflow-safe). | `linearspan` root compatibility, 15 files across `statoxide` & `alfars-risk/src/spectral.rs` (`exact_pow2_scale`), `so-linalg/src/view.rs`. |
| `minor::gram_midpoint_negative` (internal) | Return the exact parity of the number of singular values below a half-integer multiple of the smallest positive binary64 value, through the first normal binade. Accept finite, nonempty tall or square matrices. | [Thin SVD](../architecture/numerics.md#deciding-a-subnormal-rounding-from-the-input) uses column prefixes to distinguish a true null direction from lost range. |
| `exact::{sum_triple_products, scaled_triple_sum, scaled_quadruple_sum, sum_scaled_triple_products}` | Accumulate signed products before rounding. The shifted triple sum accepts one exponent in `-3200..=3200` per term, returns a binary64 result rounded once and reports a nonzero sum outside the representable range. | StatOxide and alfa.rs spectral solves, weighted Gram and risk quadratic forms. |
| `exact::{two_sum, dd_add_with_err, neumaier_sum, ExactAccumulator}` | Knuth `two_sum`, 106-bit double-double add with error bound, fast Neumaier sum with automatic 2176-bit (34-limb/sign) fixed-point `ExactAccumulator` fallback on cancellation/overflow (single RNE round). | `so-linalg/src/group.rs`, `so-linalg/src/decomp.rs`, `so-infer`, `so-reg`, `so-stats`. |
| `serde` (optional feature) | Encode `Mat<f64>` as `(nrows, ncols, row_major_data)` in either layout. Validate finiteness in both directions and check shape on input. | Matrix adapters across `so-reg`, `so-tsa`, `so-multivar`, `so-panel`, `so-survival`, `so-bayes`. |

### Interleaved group sums

StatOxide covariance estimators can keep one `NeumaierSum` per group.
`new` and `reset` produce a zero sum. `add(x)` processes one term in input
order and returns a typed error without changing the state on a non-finite
value or a count overflow. The index counts accepted terms in that group.
`finish()` returns `Some(total)` or `None` using the same cancellation and
overflow checks as `neumaier_sum`. Replay all terms of each flagged group
through `ExactAccumulator`. Each operation takes constant time without
heap allocation. The caller retains the terms and group labels.

### Aligned lookup tables

`AlignedVec::try_resize(&mut self, new_len: usize, value: T) -> Result<()>`
for `T: Clone` preserves the common prefix. For example, a lookup table can
keep zero as a valid index and fill new slots with `u32::MAX`. Growth within
capacity reuses the buffer. Shrinking drops the removed elements and retains
capacity. Invalid alignment returns `Error::InvalidInput`. Size overflow or
buffer allocation failure returns `Error::AllocationFailed`. Both errors
preserve the pointer, capacity, length and contents.

### ArborSum storage contracts

These operations serve `arborsum-core` without requiring a solver crate, Rayon or Serde.

- **Arena reuse.** `AlignedVec::pop(&mut self) -> Option<T>` moves the last
  initialized element to the caller, transferring its destructor exactly once.
  Empty buffers return `None`. Capacity and alignment survive pop and reuse,
  including for zero-sized elements.
- **Dense dataset views.** `MatRef::as_storage_slice(self) -> &'a [T]` borrows
  the span from the first through the last logical element. A subview retains
  interior gaps and excludes trailing padding. Index with the view's row and
  column strides. Empty views return an empty slice.
- **Sparse dataset views.** `CsrStorage<'a, T: Float>` borrows `indptr: &[usize]`,
  `indices: &[u32]` and `values: &[T]`. Validate the checked row count plus one,
  nondecreasing pointers, lengths relative to `indptr[0]` and strictly increasing,
  in-bounds column indices per row. Preserve stored `NaN`, `±Inf` and signed zeros
  bit for bit so dataset code can apply its own missing-value rules. Expose
  `nrows`, `ncols`, `nnz`, `is_empty`, `const fn base_offset`, `const fn row_range`,
  binary-search `get`, zero-alloc `to_dense_row_major_f64_into`, all three slices
  and `row_entries`.
  Checked `slice_rows` keeps original pointer values and borrows only the selected
  entries in O(1), including nested and empty ranges. Numerical CSR inputs
  require the [sparse crate's finite-value check](sparse.md).
  `core::csr::CsrBuffers` owns validated buffers so `CsrMat::as_view` can
  borrow them in O(1) without an unchecked constructor.

---

## 2. Verification Requirements

1. **Miri strict provenance:** `MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-core --lib` passes 100%, covering `AlignedVec` (including zero-sized, realloc, alignment 64/128, drop), `Workspace` (nested scopes, alignment padding, reuse), and strided `MatRef`/`MatMut` split-borrows.
2. **Zero-alloc hot loop:** `CountingAllocator` integration test confirms strictly `0` allocations after `Workspace` warm-up.
3. **Numerical edge cases:** `l2_norm`, `exact_pow2_scale`, `two_sum`, `dd_add_with_err`, `neumaier_sum`, and `ExactAccumulator` verified on `[]`, `±0.0`, `f64::from_bits(1)` (min subnormal), `f64::MAX` boundary pairs, `[2^60, 1.0, -2^60]` catastrophic cancellation, `±Inf`, and `NaN`.
4. **MSRV 1.88:** Compiles cleanly with `cargo +1.88 check -p linearspan-core --all-targets`.
5. **Storage:** Test pop/drop ownership and reuse under Miri, strided and split
   view span bounds, malformed CSR structures, and zero-copy row slices with
   nonzero bases and non-finite `f32` and `f64` payloads.
