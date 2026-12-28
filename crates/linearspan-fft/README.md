# linearspan-fft

Pure-Rust PocketFFT-style 1D and batched `FFT`, `IFFT`, `RFFT`, `IRFFT`, and
`DCT-II` / `DCT-III` / `IDCT-II` engine with zero external dependencies, reusable
64-byte aligned `Workspace` scratch, exact power-of-two extreme-scale protection,
and `0`-ULP cross-ISA determinism across `Scalar`, `AVX2+FMA`, `AVX-512`, and `NEON`.

```toml
[dependencies]
linearspan-fft = "0.1"
linearspan-core = "0.1"
```

## Quick Start

```rust
use linearspan_core::{Complex64, Result, Workspace};
use linearspan_fft::{DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan};

fn main() -> Result<()> {
    let mut ws = Workspace::new();

    // Complex FFT / IFFT round-trip
    let plan = FftPlan::new(8)?;
    let input: Vec<Complex64> = (0..8)
        .map(|k| Complex64::new(k as f64 + 1.0, -(k as f64) * 0.5))
        .collect();
    let mut freq = vec![Complex64::default(); 8];
    let mut round = vec![Complex64::default(); 8];
    plan.exec_into(FftDirection::Forward, FftNorm::Backward, &input, &mut freq, &mut ws)?;
    plan.exec_into(FftDirection::Backward, FftNorm::Backward, &freq, &mut round, &mut ws)?;
    assert!((round[3].re - input[3].re).abs() < 1e-13);

    // Real RFFT / IRFFT
    let rplan = RfftPlan::new(15)?;
    let real_in: Vec<f64> = (0..15).map(|k| (k as f64) * 0.25 - 1.0).collect();
    let mut spec = vec![Complex64::default(); rplan.complex_len()];
    let mut real_out = vec![0.0; 15];
    rplan.rfft_into(FftNorm::Backward, &real_in, &mut spec, &mut ws)?;
    rplan.irfft_into(FftNorm::Backward, &spec, &mut real_out, &mut ws)?;
    assert!((real_out[7] - real_in[7]).abs() < 1e-13);

    // Orthogonal DCT-II / IDCT-II
    let dplan = DctPlan::new(16)?;
    let mut dct_buf: Vec<f64> = (0..16).map(|k| k as f64 + 0.5).collect();
    let orig = dct_buf.clone();
    dplan.dct2_in_place(DctNorm::Ortho, &mut dct_buf, &mut ws)?;
    dplan.dct3_in_place(DctNorm::Ortho, &mut dct_buf, &mut ws)?;
    assert!((dct_buf[5] - orig[5]).abs() < 1e-13);
    Ok(())
}
```

## Features & Architecture

- **Default `simd` feature:** Enables runtime-dispatched `x86_64` AVX-512 / AVX2+FMA and
  `aarch64` NEON kernels (sequential `tw8_v8` packed Radix-8 + 2/3/4/5 Stockham, set-skewed
  64B-aligned L1d ping-pong scratch, L2 tile-batched `ColMajor`, and SIMD 1-transpose
  strip-Bailey) with `0`-ULP bitwise parity against the pure-safe `f64::mul_add` scalar
  engine. Disable default features (`--no-default-features`) for a 100% pure-safe scalar
  build with zero `unsafe` blocks compiled.
- **Optional `rayon` feature (default OFF):** Enables deterministic multi-threaded batched
  column transforms (`0`-ULP `Par::Seq == Par::Threads(n)`).
- **Phase-2 composability:** Batched split-complex and real transforms accept arbitrary
  strided `MatRef` / `MatMut` views, allowing 2D/3D FFTs and RFFTs to compose via zero-copy
  `transpose_mut()` views, Track 4 Toeplitz/Hankel/circulant operators to pad to
  `next_smooth_len(m + n - 1)`, and Track 9 orthogonal DCT sketches to run in place with
  zero heap allocations.

Requires Rust 1.89 or later. Licensed under MIT or Apache-2.0 at your option.
