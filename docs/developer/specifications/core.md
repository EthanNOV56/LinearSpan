# Specification: `linearspan-core` (Layer 0)

- **Layer:** L0 (`zero_workspace_deps`, `no_build_rs`, zero mandatory external deps)
- **Safety:** `#![deny(unsafe_code)]`; scoped `#[allow(unsafe_code, reason = "...")]` permitted **only** in allowlisted files registered in [`tools/policy/policy.toml`](../../../tools/policy/policy.toml): [`src/arena/aligned_vec.rs`](../../../crates/linearspan-core/src/arena/aligned_vec.rs), [`src/validate/simd_x86.rs`](../../../crates/linearspan-core/src/validate/simd_x86.rs), and [`src/validate/simd_neon.rs`](../../../crates/linearspan-core/src/validate/simd_neon.rs) (all Miri strict-provenance gated).
- **Features:**
  - `default = ["simd"]` (`simd = []`, zero external dependencies) — enables runtime-dispatched 4-ISA finite validation (`x86_64` AVX-512 / AVX2, `aarch64` NEON). Disabling `simd` (`--no-default-features`) compiles the 100% pure-safe scalar validation fallback.
  - Optional external-dependency features (default OFF):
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
| `validate` | `validate_finite_slice`, `validate_finite_slice_named`, `validate_finite_slice_f32`, `validate_finite_slice_f32_named` (4-ISA runtime-dispatched `sNaN`-exception-free integer-bit ascending block-wise validation reporting the exact earliest non-finite index), `validate_finite_mat`, `validate_finite_mat_named` (layout-invariant deterministic earliest column-major linear offset), `validate_non_empty_mat`, `validate_square_mat`, `check_slice_shape` (overflow-safe `checked_mul`). | All `so-linalg` solvers, `alfars-risk`, `alfars-book`, `arborsum-core`. |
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

### 4-ISA SIMD finite validation

[`validate.rs`](../../../crates/linearspan-core/src/validate.rs) orchestrates
fail-closed finiteness validation over `f64` and `f32` slices and strided
matrices, delegating long scans (when `feature = "simd"` is enabled) to two
quarantined allowlisted modules:
[`validate/simd_x86.rs`](../../../crates/linearspan-core/src/validate/simd_x86.rs)
and
[`validate/simd_neon.rs`](../../../crates/linearspan-core/src/validate/simd_neon.rs).

- **4-ISA runtime parity:** Supports `x86_64` AVX-512
  (`avx512f + avx512dq + avx512vl + avx2`), `x86_64` AVX2 (`avx2`), `aarch64`
  NEON (`neon`), and a 100% pure-safe blocked scalar integer-bit fallback
  (`--no-default-features` and other targets). On `x86_64`, capability
  detection is cached in a 1-byte `AtomicU8` (`X86_VALIDATE_CAPS`) so hot
  calls pay one relaxed byte load.
- **`sNaN`-exception-free integer bit checks:** Every backend loads raw
  integer bits via strict-provenance fixed-array chunk references and executes
  exclusively integer bitwise masks and unsigned 32-bit extrema—zero
  floating-point instructions inspect input lanes, avoiding `FE_INVALID`
  exceptions on signaling `NaN` payloads:
  - `f32`: masks bit 31 (`0x7FFF_FFFF`) and checks unsigned 32-bit block
    maximum `< 0x7F80_0000`.
  - `f64`: masks with high-dword `MASK_HI = 0x7FFF_FFFF_0000_0000` (zeroing
    low dwords and sign bits) and checks unsigned 32-bit block maximum
    `< 0x7FF0_0000`, which rejects every `±Inf`, `qNaN`, and low-bit-only
    `sNaN` (`0x7FF0_0000_0000_0001`, `0xFFF0_0000_0000_0001`) identically to
    a 64-bit unsigned magnitude comparison while sharing a single 32-bit
    reduction across AVX-512, AVX2, and NEON.
- **Portable crossovers & ascending block-wise early termination:** Slices
  shorter than 512 bytes (`< 64` `f64` or `< 128` `f32`) run an inline
  branchless integer-bit scan without call, capability-probe, or `vzeroupper`
  overhead. Longer slices scan ascending `4 KiB` blocks (`512` `f64` /
  `1,024` `f32` in production; `64` / `128` under Miri), selecting `4×`
  unrolled AVX-512 at `>= 1 KiB` (`128` `f64` / `256` `f32`) on standard
  hosts—or `>= 16 KiB` (`2,048` `f64` / `4,096` `f32`) on Intel `family 6,
  model 0x55` hosts to keep medium slices on 256-bit YMM. On the first dirty
  block, a `#[cold]` scalar locator returns the exact earliest offending index
  (`Error::NonFiniteInput { name, index }`) in `O(index + block)` work without
  reading subsequent blocks.
- **`validate_finite_mat` / `validate_finite_mat_named` integration:**
  Contiguous column-major matrices delegate directly to SIMD slice validation.
  Strided column-major views scan each active column slice while skipping
  inactive inter-column padding. Contiguous and strided row-major views
  fast-path through the SIMD scanner and, on the first dirty block, fall back
  to canonical column-major order so the reported linear offset
  `col * nrows + row` stays strictly deterministic across all physical layouts.

---

## 2. Verification Requirements

1. **Miri strict provenance (x64, AVX2, AVX-512):** `just miri`,
   `just miri-avx2` (`-C target-feature=+avx2,+fma`), and `just miri-avx512`
   (`-C target-feature=+avx512f,+avx512dq,+avx512vl,+fma`) all pass 100% on
   `linearspan-core --lib` with `-Zmiri-strict-provenance`, covering
   `AlignedVec` (including zero-sized, realloc, alignment 64/128, drop),
   `Workspace` (nested scopes, alignment padding, reuse), strided
   `MatRef`/`MatMut` split-borrows, and all `validate` SIMD kernels across
   block boundaries and unaligned slice starts.
2. **Pure-safe scalar fallback:** `cargo test -p linearspan-core --no-default-features`
   and `just test-no-simd` verify 100% bit-exact parity of the scalar
   validation fallback across IEEE-754 edge patterns (`±0.0`, subnormals,
   `±Inf`, `qNaN`, low-bit `sNaN`) and multi-hit earliest-index cases.
3. **Zero-alloc hot loop:** `CountingAllocator` integration test
   (`zero_alloc_arena`) confirms strictly `0` allocations after `Workspace`
   warm-up and across repeated clean `validate_finite_slice`,
   `validate_finite_slice_f32`, and `validate_finite_mat` calls at short,
   medium, and multi-block lengths.
4. **Numerical edge cases:** `l2_norm`, `exact_pow2_scale`, `two_sum`, `dd_add_with_err`, `neumaier_sum`, and `ExactAccumulator` verified on `[]`, `±0.0`, `f64::from_bits(1)` (min subnormal), `f64::MAX` boundary pairs, `[2^60, 1.0, -2^60]` catastrophic cancellation, `±Inf`, and `NaN`.
5. **MSRV 1.89:** Compiles cleanly with `cargo +1.89 check -p linearspan-core --all-targets`.
6. **Storage:** Test pop/drop ownership and reuse under Miri, strided and split
   view span bounds, malformed CSR structures, and zero-copy row slices with
   nonzero bases and non-finite `f32` and `f64` payloads.
