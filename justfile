# LinearSpan workspace task runner (Linux / macOS / Windows).

set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

export CARGO_BUILD_JOBS := env_var_or_default("CARGO_BUILD_JOBS", "4")
export RAYON_NUM_THREADS := env_var_or_default("RAYON_NUM_THREADS", "4")

python := env_var_or_default("LINEARSPAN_PYTHON", "uv run --project crates/linearspan-bench python")

# Show all available recipes
default:
    @just --list

# Format all workspace crates in place
fmt-fix:
    cargo fmt --all

# Check formatting across the entire workspace
fmt:
    cargo fmt --all -- --check

# Run Clippy across all workspace targets with warnings denied
lint:
    cargo clippy --workspace --all-targets -- -D warnings

# Run Clippy with SIMD disabled (verifies pure-safe scalar build path)
lint-no-simd:
    cargo clippy --no-default-features --features dense,sparse,fft,vml --all-targets -- -D warnings

# Audit dependencies, licenses, advisories, bans, and sources with cargo-deny
deny:
    cargo deny check advisories bans sources licenses

# Enforce 4-layer DAG, unsafe isolation, lint ratchet, structural hygiene, and OSS cleanliness
policy:
    {{python}} -B tools/policy/check_policy.py

# Check only the current git diff against safety regressions
policy-diff:
    {{python}} -B tools/policy/check_policy.py --diff

# Verify runtime provenance and archived snapshots are OSS-clean (pass optional file/dir paths)
provenance-check *args:
    {{python}} -B tools/bench/provenance.py --check {{args}}

# Verify rustdoc builds with zero warnings and zero broken intra-doc links
doc-check:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Verify MSRV (Rust 1.89) compilation across all publishable crates
msrv:
    cargo +1.89 check --all-targets

# Run Python unit tests for workspace policy, oracle, provenance, and benchmark tools
test-tools:
    {{python}} -B -m unittest discover -s tools/tests -p 'test_*.py'

# Run workspace tests, doctests and the benchmark protocol checks
test:
    cargo test --workspace
    cargo test --doc --workspace
    {{python}} -B -m unittest discover -s tools/tests -p 'test_*.py'

# Run publishable workspace tests with SIMD disabled (verifies pure-safe scalar fallback at runtime)
test-no-simd:
    cargo test --no-default-features --features dense,sparse,fft,vml

# Run linearspan-core tests with the optional serde feature enabled
test-serde:
    cargo test -p linearspan-core --features serde

# Run unit tests for a single crate (e.g., `just test-crate linearspan-core`)
test-crate crate:
    cargo test -p {{crate}}

# Run Miri with strict provenance across L0/L1 crates and zero-alloc harnesses
miri:
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-core --lib --test zero_alloc_arena
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-blas --lib
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-fft --lib --test zero_alloc_fft
    MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-vml --lib --test zero_alloc_vml

# Run Miri with strict provenance and AVX2+FMA enabled across L0/L1 SIMD kernels
miri-avx2:
    RUSTFLAGS="-C target-feature=+avx2,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-core --lib
    RUSTFLAGS="-C target-feature=+avx2,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-blas --lib
    RUSTFLAGS="-C target-feature=+avx2,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-fft --lib
    RUSTFLAGS="-C target-feature=+avx2,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-vml --lib

# Run Miri with strict provenance and AVX-512+FMA enabled across L0/L1 SIMD kernels
miri-avx512:
    RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512vl,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-core --lib
    RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512vl,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-blas --lib
    RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512vl,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-fft --lib
    RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512vl,+fma" MIRIFLAGS="-Zmiri-strict-provenance" cargo +nightly miri test -p linearspan-vml --lib

# Run the full static verification gate sequentially
check: fmt lint policy deny doc-check
    cargo check --workspace --all-targets

# Run full local CI (static checks + MSRV + tests + scalar fallback + serde)
ci: check msrv test test-no-simd test-serde

# Run release smoke / benchmark CLI
bench *args:
    cargo run --release -p linearspan-bench -- {{args}}

# Run Wave 4 reusable Woodbury and weighted orthogonal projector benchmarks
bench-wave4:
    cargo run --release -p linearspan-bench -- --bench-wave4

# Run Wave 6b pure-LA multi-operator composition pipeline benchmarks
bench-pipelines:
    cargo run --release -p linearspan-bench -- --bench-pipelines

# Run Wave 5 FFT / RFFT / DCT-II/III paired benchmarks
bench-fft:
    cargo run --release -p linearspan-bench -- --bench-fft

# Run Wave 6 VML (exp, expm1, ln, log1p, sqrt) paired benchmarks
bench-vml:
    cargo run --release -p linearspan-bench -- --bench-vml

# Equal-input Rust, NumPy and optional SciPy timings. The TSV goes to stdout, diagnostic JSON to stderr.
bench-ecosystem *args:
    @cargo build --release -p linearspan-bench
    @{{python}} -B tools/bench/benchmark_ecosystem.py {{args}}

# Compare ndarray-linalg solvers using system OpenBLAS (opt-in)
bench-ndarray-linalg *args:
    @cargo build --release -p linearspan-bench --features ndarray-linalg
    @{{python}} -B tools/bench/benchmark_ecosystem.py --ndarray-linalg {{args}}

# Run Eigen and SuiteSparse CHOLMOD in a separate process (C++20, pkg-config)
bench-eigen *args:
    @cargo build --release -p linearspan-bench
    @{{env_var_or_default("CXX", "c++")}} -std=c++20 -O3 -DNDEBUG -march=native -fopenmp crates/linearspan-bench/eigen.cpp $(pkg-config --cflags --libs eigen3 CHOLMOD) -o "{{env_var_or_default("CARGO_TARGET_DIR", "target")}}/release/linearspan-eigen"
    @{{python}} -B tools/bench/benchmark_ecosystem.py --eigen {{args}}

# List and build archives for all seven publishable crates without uploading
publish-check:
    {{python}} -B tools/policy/check_packages.py
