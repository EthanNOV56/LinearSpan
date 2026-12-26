//! Synchronous worker for the cross-library benchmarks in tools/bench/benchmark_ecosystem.py.
//! Each process prepares one immutable fixture and warms all reusable buffers.
//! Only the kernel loop runs between the two clock reads. Process startup,
//! deserialization, result extraction, IPC and independent checks stay outside.

mod faer_adapter;
mod linearspan_adapter;
mod nalgebra_adapter;
mod ndarray_adapter;
#[cfg(feature = "ndarray-linalg")]
mod ndarray_linalg_adapter;

use std::hint::black_box;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Dot,
    Norm,
    Gemv,
    Gemm,
    Gram,
    Weighted,
    SyrkDiag,
    Cholesky,
    CholRhs,
    CholInverse,
    Solve,
    LeastSquares,
    SymEig,
    Svd,
    Hp,
    HpReuse,
    GridDirect,
    GridCg,
    GridCgMatrixFree,
    SpmvCsr,
    SpmmCsr,
    Lyapunov,
    Sylvester,
    GenSymEig,
    RealSchur,
    Toeplitz,
    Durbin,
    NearestPsd,
    SqrtPsd,
}

// Use the same cache-line alignment for vector kernels across all engines.
enum Input {
    Plain(Vec<f64>),
    Aligned(linearspan::AlignedVec<f64>),
}

impl Input {
    fn new(op: Op, len: usize) -> Result<Self, String> {
        if matches!(op, Op::Dot | Op::Norm) {
            Ok(Self::Aligned(
                linearspan::AlignedVec::try_zeroed(len).map_err(error)?,
            ))
        } else {
            Ok(Self::Plain(vec![0.; len]))
        }
    }
}

impl std::ops::Deref for Input {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self {
            Self::Plain(v) => v,
            Self::Aligned(v) => v,
        }
    }
}

impl std::ops::DerefMut for Input {
    fn deref_mut(&mut self) -> &mut [f64] {
        match self {
            Self::Plain(v) => v,
            Self::Aligned(v) => v,
        }
    }
}

struct Job {
    op: Op,
    m: usize,
    n: usize,
    threads: usize,
    strides: (usize, usize),
    x: Input,
    y: Input,
}

impl Job {
    fn row_major_output(&self) -> bool {
        matches!(self.op, Op::SyrkDiag | Op::Gemv)
    }
    fn scale(&self) -> f64 {
        1.0 / (self.m - 1) as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Engine {
    LinearSpan,
    Faer,
    Ndarray,
    #[cfg(feature = "ndarray-linalg")]
    NdarrayLinalg,
    Nalgebra,
}

impl Engine {
    fn version(self) -> &'static str {
        match self {
            Self::LinearSpan => env!("CARGO_PKG_VERSION"),
            Self::Faer => "0.23.2",
            Self::Ndarray => "0.17.2",
            #[cfg(feature = "ndarray-linalg")]
            Self::NdarrayLinalg => "0.18.1",
            Self::Nalgebra => "0.34.2",
        }
    }
}

fn parse(header: &str) -> Result<(Engine, Job, usize), String> {
    let mut fields = header.split_whitespace();
    let engine = match fields.next() {
        Some("linearspan") => Engine::LinearSpan,
        Some("faer") => Engine::Faer,
        Some("ndarray") => Engine::Ndarray,
        #[cfg(feature = "ndarray-linalg")]
        Some("ndarray-linalg") => Engine::NdarrayLinalg,
        #[cfg(not(feature = "ndarray-linalg"))]
        Some("ndarray-linalg") => {
            return Err("enable linearspan-bench's ndarray-linalg feature".into());
        }
        Some("nalgebra") => Engine::Nalgebra,
        _ => return Err("unknown ecosystem engine".into()),
    };
    use Op::*;
    let command = fields.next();
    let op = match command {
        Some("dot") => Dot,
        Some("norm") => Norm,
        Some("gemv") => Gemv,
        Some("gemm") => Gemm,
        Some("gram" | "packed" | "skiprows" | "skipcols") => Gram,
        Some("weighted") => Weighted,
        Some("syrk_diag") => SyrkDiag,
        Some("cholesky") => Cholesky,
        Some("cholrhs") => CholRhs,
        Some("cholinverse") => CholInverse,
        Some("solve") => Solve,
        Some("lstsq") => LeastSquares,
        Some("eigh") => SymEig,
        Some("svd") => Svd,
        Some("hp") => Hp,
        Some("hpreuse") => HpReuse,
        Some("griddirect") => GridDirect,
        Some("gridcg") => GridCg,
        Some("gridcg_op") => GridCgMatrixFree,
        Some("spmv_csr") => SpmvCsr,
        Some("spmm_csr") => SpmmCsr,
        Some("lyapunov") => Lyapunov,
        Some("sylvester") => Sylvester,
        Some("gensymeig") => GenSymEig,
        Some("schur") => RealSchur,
        Some("toeplitz") => Toeplitz,
        Some("durbin") => Durbin,
        Some("nearest_psd") => NearestPsd,
        Some("sqrt_psd") => SqrtPsd,
        _ => return Err("unknown ecosystem operation".into()),
    };
    let mut field = || {
        fields
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&x| x > 0)
            .ok_or("expected a positive integer")
    };
    #[cfg(feature = "ndarray-linalg")]
    if engine == Engine::NdarrayLinalg
        && !matches!(op, Cholesky | Solve | LeastSquares | SymEig | Svd)
    {
        return Err("unsupported ndarray-linalg operation".into());
    }
    let (m, n, threads, inner) = (field()?, field()?, field()?, field()?);
    let pitched = matches!(command, Some("skiprows" | "skipcols"));
    let physical = m
        .checked_mul(n)
        .and_then(|len| len.checked_mul(if pitched { 2 } else { 1 }))
        .filter(|&len| len <= 4_194_304)
        .ok_or("ecosystem input too large")?;
    // Bound input, output and solver storage before allocating anything.
    if fields.next().is_some()
        || !matches!(threads, 1 | 4)
        || inner > 1_000_000
        || n > 2048
        || (matches!(
            op,
            Hp | HpReuse
                | GridDirect
                | GridCg
                | GridCgMatrixFree
                | SpmvCsr
                | SpmmCsr
                | Lyapunov
                | Sylvester
                | GenSymEig
                | RealSchur
                | Toeplitz
                | Durbin
                | NearestPsd
                | SqrtPsd
        ) && (engine != Engine::LinearSpan || threads != 1))
        || (engine == Engine::Faer && command == Some("skipcols"))
        || (threads != 1 && matches!(command, Some("packed" | "skiprows" | "skipcols")))
        || (matches!(engine, Engine::Ndarray | Engine::Nalgebra) && threads != 1)
        || (matches!(op, Norm | Dot | Gemv | CholRhs | CholInverse) && threads != 1)
        || (matches!(
            op,
            Cholesky | CholRhs | CholInverse | Solve | LeastSquares | SymEig | Svd
        ) && engine == Engine::Ndarray)
        || match op {
            Dot | Norm => n != 1,
            Toeplitz | Durbin => n != 1 || m > 4096,
            Gemm | Cholesky | CholRhs | CholInverse | Solve | SymEig | GenSymEig => m != n,
            RealSchur => m != n || n > 512,
            NearestPsd | SqrtPsd => m != n || n > 1024,
            Svd => m > 2048,
            Hp | HpReuse => m < 5 || n != 3,
            GridDirect | GridCg | GridCgMatrixFree | SpmvCsr => !(2..=256).contains(&m) || n != 1,
            SpmmCsr => !(2..=256).contains(&m) || !(1..=64).contains(&n),
            Lyapunov | Sylvester => m != n || n > 128,
            LeastSquares => m < n,
            SyrkDiag => m < 2,
            _ => false,
        }
    {
        return Err("invalid ecosystem shape, thread budget or kernel".into());
    }
    let strides = match command {
        Some("gemv" | "syrk_diag" | "packed") => (n, 1),
        Some("skiprows") => (2 * n, 1),
        Some("skipcols") => (2 * n, 2),
        _ => (1, m),
    };
    let rhs = match op {
        CholRhs => 5 * n,
        GridCg | GridCgMatrixFree | GridDirect | SpmvCsr => m * m,
        SpmmCsr => m * m * n,
        Hp | HpReuse | Toeplitz => m,
        Lyapunov | GenSymEig => m * n,
        Sylvester => 2 * m * n,
        Dot | Weighted | Solve | LeastSquares => m,
        Gemm => m * n,
        SyrkDiag | Gemv => n,
        _ => 0,
    };
    let x_len = if matches!(
        op,
        GridCg | GridCgMatrixFree | GridDirect | SpmvCsr | SpmmCsr
    ) {
        1
    } else if op == Durbin {
        m + 1
    } else {
        physical
    };
    Ok((
        engine,
        Job {
            op,
            m,
            n,
            threads,
            strides,
            x: Input::new(op, x_len)?,
            y: Input::new(op, rhs)?,
        },
        inner,
    ))
}

struct Session {
    input: BufReader<io::Stdin>,
    output: BufWriter<io::Stdout>,
    inner: usize,
}

type Capture<'a> = Option<&'a mut Vec<f64>>;

fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

// Return every matrix in logical column-major order regardless of the native
// layout. The validation packet is never built by a timed invocation.
fn matrix(dst: &mut Vec<f64>, rows: usize, cols: usize, get: impl Fn(usize, usize) -> f64) {
    for j in 0..cols {
        dst.extend((0..rows).map(|i| get(i, j)));
    }
}

fn read_values(input: &mut impl Read, into: &mut [f64]) -> Result<(), String> {
    let mut block = [0u8; 8192];
    for values in into.chunks_mut(1024) {
        let bytes = &mut block[..values.len() * 8];
        input.read_exact(bytes).map_err(error)?;
        for (slot, &raw) in values.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *slot = f64::from_le_bytes(raw);
            if !slot.is_finite() {
                return Err("non-finite benchmark input".into());
            }
        }
    }
    Ok(())
}

impl Session {
    fn run(&mut self, mut f: impl FnMut(Capture<'_>) -> Result<(), String>) -> Result<(), String> {
        loop {
            let mut cmd = [0];
            self.input.read_exact(&mut cmd).map_err(error)?;
            match cmd[0] {
                b't' => {
                    let start = Instant::now();
                    for _ in 0..self.inner {
                        f(None)?;
                    }
                    let elapsed = start.elapsed().as_nanos();
                    writeln!(self.output, "{elapsed}").map_err(error)?;
                }
                b'v' => {
                    let mut data = Vec::new();
                    f(Some(&mut data))?;
                    writeln!(self.output, "{}", data.len()).map_err(error)?;
                    for x in data {
                        self.output.write_all(&x.to_le_bytes()).map_err(error)?;
                    }
                }
                b'q' => return Ok(()),
                _ => return Err("invalid sample command".into()),
            }
            self.output.flush().map_err(error)?;
        }
    }
}

pub(crate) fn worker() -> Result<(), String> {
    let mut input = BufReader::new(io::stdin());
    let mut header = String::new();
    input
        .by_ref()
        .take(256)
        .read_line(&mut header)
        .map_err(error)?;
    if !header.ends_with('\n') {
        return Err("invalid ecosystem header".into());
    }
    let (engine, mut job, inner) = parse(&header)?;
    read_values(&mut input, &mut job.x)?;
    read_values(&mut input, &mut job.y)?;
    let mut session = Session {
        input,
        output: BufWriter::new(io::stdout()),
        inner,
    };
    writeln!(session.output, "{}", engine.version()).map_err(error)?;
    session.output.flush().map_err(error)?;
    let job = black_box(&job);
    match engine {
        Engine::LinearSpan => linearspan_adapter::run(&mut session, job),
        Engine::Faer => faer_adapter::run(&mut session, job),
        Engine::Ndarray => ndarray_adapter::run(&mut session, job),
        #[cfg(feature = "ndarray-linalg")]
        Engine::NdarrayLinalg => ndarray_linalg_adapter::run(&mut session, job),
        Engine::Nalgebra => nalgebra_adapter::run(&mut session, job),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_shapes_and_thread_budgets() {
        for arg in [
            "unknown dot 9 1 1 1",
            "faer z 4 4 1 1",
            "faer gridcg 50 1 1 1",
            "linearspan griddirect 257 1 1 1",
            "linearspan lyapunov 256 256 1 1",
            "linearspan hp 10 2 1 1",
            "linearspan hp 4 3 1 1",
            "linearspan hpreuse 5000 3 4 1",
            "faer skipcols 17 3 1 4",
            "ndarray cholrhs 9 9 1 3",
            "faer svd 2049 6 1 2",
            "nalgebra norm 9 9 1 5",
            "linearspan skipcols 2147483649 1 1 4",
            "linearspan skiprows 4194304 1 1 1",
            "faer gemm 2 6 1 1",
            "linearspan syrk_diag 1 5 1 2",
            "ndarray svd 8 8 1 1",
            "nalgebra gemv 4 8 4 1",
            "ndarray gram 1 18446744073709551615 1 1",
            "faer dot 9 1 1 0",
            "faer lstsq 5 8 1 1",
            "linearspan cholesky 8 8 1 1 x",
        ] {
            assert!(parse(arg).is_err(), "{arg}");
        }
        let (_, job, inner) = parse("linearspan weighted 17 3 4 8").unwrap();
        assert_eq!((job.x.len(), job.y.len(), inner), (51, 17, 8));
        for (op, stride, len) in [
            ("packed", (3, 1), 51),
            ("skiprows", (6, 1), 102),
            ("skipcols", (6, 2), 102),
        ] {
            let (_, job, _) = parse(&format!("linearspan {op} 17 3 1 1")).unwrap();
            assert_eq!((job.strides, job.x.len(), job.op), (stride, len, Op::Gram));
        }
        let (_, job, _) = parse("faer cholrhs 9 9 1 3").unwrap();
        assert_eq!(job.y.len(), 45);
        for (op, m, n, xlen, ylen) in [
            ("hp", 99, 3, 297, 99),
            ("gridcg", 50, 1, 1, 2500),
            ("gridcg_op", 50, 1, 1, 2500),
            ("spmv_csr", 50, 1, 1, 2500),
            ("spmm_csr", 50, 16, 1, 40_000),
            ("lyapunov", 32, 32, 1024, 1024),
            ("sylvester", 32, 32, 1024, 2048),
            ("gensymeig", 64, 64, 4096, 4096),
            ("schur", 64, 64, 4096, 0),
            ("toeplitz", 100, 1, 100, 100),
            ("durbin", 100, 1, 101, 0),
            ("nearest_psd", 64, 64, 4096, 0),
            ("sqrt_psd", 64, 64, 4096, 0),
        ] {
            let (_, job, _) = parse(&format!("linearspan {op} {m} {n} 1 1")).unwrap();
            assert_eq!((job.x.len(), job.y.len()), (xlen, ylen));
        }
        assert!(parse("linearspan svd 6 27 1 2").is_ok());
    }

    #[test]
    fn vector_inputs_preserve_wire_bytes_and_cache_line_alignment() {
        for engine in ["linearspan", "faer", "ndarray", "nalgebra"] {
            for m in [1, 64, 4099] {
                for (op, rhs) in [("dot", m), ("norm", 0)] {
                    let (_, mut job, _) = parse(&format!("{engine} {op} {m} 1 1 1")).unwrap();
                    assert_eq!((job.x.len(), job.y.len()), (m, rhs));
                    let payload: Vec<_> = (0..m + rhs)
                        .flat_map(|i| (-(i as f64)).to_le_bytes())
                        .collect();
                    let mut wire = payload.as_slice();
                    for values in [&mut job.x, &mut job.y] {
                        read_values(&mut wire, values).unwrap();
                        if !values.is_empty() {
                            assert_eq!(values.as_ptr().addr() % 64, 0);
                        }
                    }
                    assert!(wire.is_empty());
                    assert!(
                        job.x
                            .iter()
                            .chain(job.y.iter())
                            .flat_map(|v| v.to_le_bytes())
                            .eq(payload)
                    );
                }
            }
        }
    }

    #[test]
    fn exact_wire_values_and_malformed_packets() {
        let mut out = [0.; 1];
        read_values(&mut &(-0.0_f64).to_le_bytes()[..], &mut out).unwrap();
        assert_eq!(out[0].to_bits(), (-0_f64).to_bits());
        assert!(read_values(&mut &[0; 7][..], &mut out).is_err());
        assert!(read_values(&mut &f64::NAN.to_le_bytes()[..], &mut out).is_err());
    }

    #[test]
    fn ndarray_solver_backend_is_opt_in_and_distinct_from_matrixmultiply() {
        let request = "ndarray-linalg svd 6 27 4 1";
        assert_eq!(parse(request).is_ok(), cfg!(feature = "ndarray-linalg"));
        assert!(parse("ndarray-linalg gemm 8 8 1 1").is_err());
        assert!(parse("ndarray svd 6 27 1 1").is_err());
        assert!(parse("ndarray gemm 8 8 1 1").is_ok());
    }

    #[test]
    fn reported_versions_match_the_dependency_pins() {
        let manifest = include_str!("../Cargo.toml");
        for (name, engine) in [
            ("faer", Engine::Faer),
            ("ndarray", Engine::Ndarray),
            #[cfg(feature = "ndarray-linalg")]
            ("ndarray-linalg", Engine::NdarrayLinalg),
            ("nalgebra", Engine::Nalgebra),
        ] {
            let prefix = format!("{name} = {{ version = \"={}\"", engine.version());
            assert!(manifest.lines().any(|line| line.starts_with(&prefix)));
        }
    }
}
