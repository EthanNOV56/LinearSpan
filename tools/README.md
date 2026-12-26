# LinearSpan Maintenance & Verification Tools

Python utilities, data manifests, and self-tests supporting LinearSpan's policy
gates, API coverage ratchet, differential numerical oracles, multi-engine
benchmarks, runtime provenance checks, and crate packaging.

All commands below assume the repository root as the working directory. The
workspace [`justfile`](../justfile) invokes Python via `LINEARSPAN_PYTHON`
(defaulting to `uv run --project crates/linearspan-bench python`). Plain
`python3` works for stdlib-only scripts (`check_policy.py`, `provenance.py`,
`compare_benchmarks.py`, `check_packages.py`, `upstream_linalg.py`); NumPy and
SciPy are required only for `--scipy` oracles, `benchmark_ecosystem.py`, and
their numerical self-tests.

## Inventory

### Policy, Coverage, Provenance & Packaging

| File | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| [`policy.toml`](policy.toml) | Workspace invariant config (4-layer DAG, forbidden deps, `unsafe` allowlist, strict lint ratchet, structural limits, API coverage pointer) | Loaded by `check_policy.py` | — |
| [`api_coverage.toml`](api_coverage.toml) | Monotonic oracle & benchmark coverage manifest (`347/347` tracked public numerical APIs, `0` gaps) | Loaded by `api_coverage.py` | — |
| [`check_policy.py`](check_policy.py) | Enforces all 7 workspace policy gates (`arch`, `unsafe-audit`, `strict-lint-ratchet`, `structural-hygiene`, `diff-guard`, `hygiene`, `api-coverage`) | `policy.toml`, `api_coverage.toml`, `deny.toml`, workspace files, `git diff` | Pass/fail summary on `stdout` (`0` = pass, `1` = violation) |
| [`api_coverage.py`](api_coverage.py) | Extracts non-`#[doc(hidden)]` public numerical APIs and checks live oracle and timed benchmark call sites against `api_coverage.toml` | Workspace crates, `linearspan-bench` sources, `api_coverage.toml` | `CoverageReport` consumed by `check_policy.py` |
| [`provenance.py`](provenance.py) | Collects OSS-clean git/CPU/ISA/affinity/thread/Python provenance, checks files/snapshots for leaked paths/PII/secrets, and archives dated snapshots | Runtime system/git state, `--snapshots-dir`, explicit artifact paths | JSON (`--json`), `# key=value` header (`--header`), cleanliness verdict (`--check`), or snapshot directory (`--snapshot`) |
| [`check_packages.py`](check_packages.py) | Lists, packages, and verifies dual-license archives for all five publishable crates in an isolated scratch registry | Workspace `Cargo.toml` manifests and license files | Verified `.crate` archives under `target/package/` |

### Oracles, Benchmarks & Upstream Indexing

| File | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| [`benchmark_cases.tsv`](benchmark_cases.tsv) | Canonical case manifest for `small` and `full` Rust benchmark suites (regimes 1–5) | Loaded by `compare_benchmarks.py` | — |
| [`scipy_oracles.py`](scipy_oracles.py) | Verifies `linearspan-bench --scipy` binary fixtures against NumPy, SciPy/LAPACK, and exact rational (`Fraction`) arithmetic | Binary fixture stream on `stdin` from `linearspan-bench --scipy` | Per-case error report on `stdout` (`0` = all pass, `1` = failure) |
| [`benchmark_ecosystem.py`](benchmark_ecosystem.py) | Equal-input paired multi-engine timing driver (`faer`, `nalgebra`, `ndarray`, NumPy, SciPy, `ndarray-linalg`, Eigen, CHOLMOD) | Release `linearspan-bench` binary (plus optional `linearspan-eigen` C++ worker) | Provenance-headed TSV on `stdout`, diagnostic JSON on `stderr`, optional `--metadata-json` |
| [`ecosystem_plan.py`](ecosystem_plan.py) | Deterministic case catalog, RNG seeds, rival schedules, and sample plans shared by `benchmark_ecosystem.py` and `compare_benchmarks.py` | Imported module | Schedule iterators, manifest keys, sample plans |
| [`ecosystem_validation.py`](ecosystem_validation.py) | Deterministic binary64 fixture generators, native NumPy kernels, wire codecs, and out-of-timer numerical checks | Imported by `benchmark_ecosystem.py` | Input arrays, wire packets, normalized numerical errors |
| [`scipy_benchmark.py`](scipy_benchmark.py) | Native SciPy dense and sparse solver timing adapters | Imported only by `benchmark_ecosystem.py --scipy` | Timed callables and BLAS/LAPACK version tag |
| [`compare_benchmarks.py`](compare_benchmarks.py) | Validates repeated TSV runs against manifests/schedules and runs provenance-aware cross-commit diffs (`--diff OLD NEW`) | One or more TSV files or snapshot directories, optional `--manifest` | Tabular pass/fail or diff report on `stdout`, summary & warnings on `stderr` |
| [`upstream_linalg.py`](upstream_linalg.py) | Offline static test-definition indexer for external linear algebra checkouts (`faer-rs`, `nalgebra`, `ndarray`, `numpy`, `scipy`, `ndarray-linalg`, plus `--extra-repos`) | Local source checkouts under `--root` | `all.csv`, `unique.csv`, and `summary.json` under `--out` |

### Unit Tests

| File | Covers |
| --- | --- |
| [`test_api_coverage.py`](test_api_coverage.py) | Monotonic API coverage ratchet, baseline closure isolation, and stale-gap detection |
| [`test_compare_benchmarks.py`](test_compare_benchmarks.py) | Manifest validation, exact-sample ratio checks, comment headers, and `--diff` scoring |
| [`test_ecosystem.py`](test_ecosystem.py) | Benchmark license isolation, paired scheduling, thread budgets, and NumPy/SciPy adapters |
| [`test_provenance.py`](test_provenance.py) | Runtime provenance fields, PII/path/secret rejection, `--check` CLI, and atomic snapshots |
| [`test_scipy_oracles.py`](test_scipy_oracles.py) | Exact rational solvers and binary fixture protocol checks for `scipy_oracles.py` |
| [`test_upstream_linalg.py`](test_upstream_linalg.py) | Offline Rust/Python static test inventory and scope filters |

## Reproducible Commands

### 1. Policy, Static Gates & API Coverage (`347/347`)

```bash
# Full static verification gate (fmt, clippy -D warnings, policy, cargo-deny, rustdoc, cargo check)
just check

# Run the 7-gate workspace policy checker directly (includes 347/347 oracle & bench coverage ratchet)
python3 -B tools/check_policy.py

# Check only the current git diff for safety regressions
just policy-diff

# Run all Python tool self-tests (uses LINEARSPAN_PYTHON; runs all NumPy/SciPy tests under uv)
just test-tools
# Or stdlib-only discovery with system Python:
python3 -B -m unittest discover -s tools -p 'test_*.py'
```

### 2. Live Differential Oracles

```bash
# NIST StRD, faer 0.23 differential checks, full API coverage oracles, and AMD fill verification
just bench --oracles

# Independent NumPy, SciPy/LAPACK, and exact rational (Fraction) differential checks
just bench --scipy
```

### 3. Benchmarks

```bash
# Full Rust benchmark suite vs faer 0.23 (append -tsv for machine-readable output with raw samples)
just bench --bench
just bench --bench-tsv > bench.tsv

# Wave 4 reusable Cholesky Woodbury & weighted orthogonal projector benchmarks
just bench-wave4
just bench --bench-wave4-tsv > wave4.tsv

# Wave 6b pure-LA multi-operator composition pipeline benchmarks
just bench-pipelines
just bench --bench-pipelines-tsv > pipelines.tsv

# Additional release benchmark modes (small batch, v0.1.4 regime 5, Wave 3, sweeps)
just bench --bench-small
just bench --bench-v014
just bench --bench-wave3
just bench --sweeps

# Paired multi-engine benchmarks (Rust crates + NumPy, optional SciPy / ndarray-linalg / Eigen+CHOLMOD)
just bench-ecosystem --smoke
just bench-ecosystem > ecosystem.tsv
just bench-ecosystem --scipy > scipy_ecosystem.tsv
just bench-ndarray-linalg > ndarray_linalg_ecosystem.tsv
just bench-eigen > eigen_ecosystem.tsv
```

You can also invoke [`benchmark_ecosystem.py`](benchmark_ecosystem.py) directly
after `cargo build --release -p linearspan-bench` (add `--single-cpu <ID>` to
pin single-thread runs or `--metadata-json <FILE>` to save provenance JSON):

```bash
uv run --project crates/linearspan-bench python -B tools/benchmark_ecosystem.py \
  --single-cpu 0 --metadata-json metadata.json > ecosystem.tsv
```

### 4. Provenance Validation & Snapshot Archiving

```bash
# Validate live runtime provenance and all archived snapshots for zero local paths, PII, or secrets
python3 -B tools/provenance.py --check
# Equivalent justfile recipe (also accepts optional file or directory paths):
just provenance-check

# Print live runtime provenance as JSON or TSV comment headers
python3 -B tools/provenance.py --json
python3 -B tools/provenance.py --header

# Archive verified UTF-8 benchmark artifacts under docs/developer/verification/snapshots/
python3 -B tools/provenance.py --snapshot bench.tsv wave4.tsv pipelines.tsv
```

### 5. Snapshot Diffs & Repeated-Run Scoring

```bash
# Compare two archived snapshot directories (or individual TSV files) with provenance compatibility checks
python3 -B tools/compare_benchmarks.py --diff \
  docs/developer/verification/snapshots/<OLD_SNAPSHOT> \
  docs/developer/verification/snapshots/<NEW_SNAPSHOT>

# Adjust the slowdown regression threshold (default: 1.05 = 5%)
python3 -B tools/compare_benchmarks.py --diff OLD_DIR NEW_DIR --regression-threshold 1.05

# Validate repeated runs against tools/benchmark_cases.tsv or ecosystem schedules
python3 -B tools/compare_benchmarks.py --strict run1.tsv run2.tsv run3.tsv
```

### 6. Packaging Check

```bash
# Build and verify all five publishable .crate archives without uploading
just publish-check
```
