//! Independent `scipy.fft` (`pocketfft`) differential oracle for `linearspan-fft`.
//!
//! Verifies relative $\ell_2$ error $\le 10^{-13}$ across power-of-2, `{2, 3, 5}`-smooth,
//! odd `{3, 5}`-smooth, prime, composite, and Bailey four-step lengths for `fft`, `ifft`,
//! `rfft`, `irfft`, `dct2`, `dct3`, and `idct2` across all `FftNorm` / `DctNorm` modes and
//! batched `ColMajor` / `RowMajor` layouts.

use linearspan::{Complex64, Mat, Par, Workspace};
use linearspan_fft::{DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan};

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f64_slice(buf: &mut Vec<u8>, xs: &[f64]) {
    push_u64(buf, xs.len() as u64);
    for &x in xs {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_complex_slice(buf: &mut Vec<u8>, xs: &[Complex64]) {
    push_u64(buf, xs.len() as u64);
    for z in xs {
        buf.extend_from_slice(&z.re.to_le_bytes());
        buf.extend_from_slice(&z.im.to_le_bytes());
    }
}

fn push_mat_col_major(buf: &mut Vec<u8>, m: &Mat<f64>) {
    push_u64(buf, m.nrows() as u64);
    push_u64(buf, m.ncols() as u64);
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            buf.extend_from_slice(&m[(r, c)].to_le_bytes());
        }
    }
}

fn norm_code(norm: FftNorm) -> u64 {
    match norm {
        FftNorm::Backward => 0,
        FftNorm::Ortho => 1,
        FftNorm::Forward => 2,
    }
}

fn dct_norm_code(norm: DctNorm) -> u64 {
    match norm {
        DctNorm::Backward => 0,
        DctNorm::Ortho => 1,
    }
}

const FFT_SCIPY_PY: &str = r#"
import struct
import sys
import numpy as np
from scipy import fft as sfft

buf = sys.stdin.buffer.read()
pos = 0
TOL = 1e-13

def read_u64():
    global pos
    (v,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return v

def read_f64_vec():
    global pos
    n = read_u64()
    out = np.frombuffer(buf, dtype="<f8", count=n, offset=pos).copy()
    pos += 8 * n
    return out

def read_complex_vec():
    global pos
    n = read_u64()
    raw = np.frombuffer(buf, dtype="<f8", count=2 * n, offset=pos).reshape((n, 2))
    pos += 16 * n
    return (raw[:, 0] + 1j * raw[:, 1]).copy()

def read_mat():
    global pos
    r = read_u64()
    c = read_u64()
    out = np.frombuffer(buf, dtype="<f8", count=r * c, offset=pos).reshape((r, c)).copy()
    pos += 8 * r * c
    return out

def rel_l2(got, ref):
    num = float(np.linalg.norm(got - ref))
    den = max(float(np.linalg.norm(ref)), 1e-300)
    return num / den

FFT_NORMS = {0: "backward", 1: "ortho", 2: "forward"}
DCT_NORMS = {0: "backward", 1: "ortho"}

max_fft_err = 0.0
max_rfft_err = 0.0
max_dct_err = 0.0
max_batch_err = 0.0

# 1. Complex 1D FFT & IFFT
n_fft = read_u64()
for _ in range(n_fft):
    nc = read_u64()
    norm = FFT_NORMS[nc]
    x = read_complex_vec()
    got_fwd = read_complex_vec()
    got_bwd = read_complex_vec()
    ref_fwd = sfft.fft(x, norm=norm)
    ref_bwd = sfft.ifft(x, norm=norm)
    ef = rel_l2(got_fwd, ref_fwd)
    eb = rel_l2(got_bwd, ref_bwd)
    max_fft_err = max(max_fft_err, ef, eb)
    if ef > TOL or eb > TOL:
        raise AssertionError(f"1D FFT/IFFT n={len(x)} norm={norm}: ef={ef:.3e} eb={eb:.3e}")

# 2. Real 1D RFFT & IRFFT
n_rfft = read_u64()
for _ in range(n_rfft):
    nc = read_u64()
    norm = FFT_NORMS[nc]
    x = read_f64_vec()
    got_spec = read_complex_vec()
    got_back = read_f64_vec()
    ref_spec = sfft.rfft(x, norm=norm)
    ref_back = sfft.irfft(ref_spec, n=len(x), norm=norm)
    es = rel_l2(got_spec, ref_spec)
    eb = rel_l2(got_back, ref_back)
    max_rfft_err = max(max_rfft_err, es, eb)
    if es > TOL or eb > TOL:
        raise AssertionError(f"1D RFFT/IRFFT n={len(x)} norm={norm}: es={es:.3e} eb={eb:.3e}")

# 3. 1D DCT-II / DCT-III / IDCT-II
n_dct = read_u64()
for _ in range(n_dct):
    nc = read_u64()
    norm = DCT_NORMS[nc]
    x = read_f64_vec()
    got_d2 = read_f64_vec()
    got_d3 = read_f64_vec()
    got_id2 = read_f64_vec()
    ref_d2 = sfft.dct(x, type=2, norm=norm)
    ref_d3 = sfft.dct(x, type=3, norm=norm)
    ref_id2 = sfft.idct(ref_d2, type=2, norm=norm)
    e2 = rel_l2(got_d2, ref_d2)
    e3 = rel_l2(got_d3, ref_d3)
    ei = rel_l2(got_id2, ref_id2)
    max_dct_err = max(max_dct_err, e2, e3, ei)
    if e2 > TOL or e3 > TOL or ei > TOL:
        raise AssertionError(
            f"1D DCT n={len(x)} norm={norm}: dct2={e2:.3e} dct3={e3:.3e} idct2={ei:.3e}"
        )

# 4. Batched FFT / RFFT / IRFFT / DCT-II / DCT-III / IDCT-II (ColMajor & RowMajor)
n_batch = read_u64()
for _ in range(n_batch):
    in_re = read_mat()
    in_im = read_mat()
    got_fr = read_mat()
    got_fi = read_mat()
    got_rr = read_mat()
    got_ri = read_mat()
    got_ir = read_mat()
    got_d2 = read_mat()
    got_d3 = read_mat()
    got_id2 = read_mat()

    ref_f = sfft.fft(in_re + 1j * in_im, axis=0, norm="backward")
    ref_r = sfft.rfft(in_re, axis=0, norm="backward")
    ref_ir = sfft.irfft(ref_r, n=in_re.shape[0], axis=0, norm="backward")
    ref_d2 = sfft.dct(in_re, type=2, axis=0, norm="ortho")
    ref_d3 = sfft.dct(in_re, type=3, axis=0, norm="ortho")
    ref_id2 = sfft.idct(ref_d2, type=2, axis=0, norm="ortho")

    errs = [
        ("batch_fft", rel_l2(got_fr + 1j * got_fi, ref_f)),
        ("batch_rfft", rel_l2(got_rr + 1j * got_ri, ref_r)),
        ("batch_irfft", rel_l2(got_ir, ref_ir)),
        ("batch_dct2", rel_l2(got_d2, ref_d2)),
        ("batch_dct3", rel_l2(got_d3, ref_d3)),
        ("batch_idct2", rel_l2(got_id2, ref_id2)),
    ]
    for tag, err in errs:
        max_batch_err = max(max_batch_err, err)
        if err > TOL:
            raise AssertionError(f"{tag} shape={in_re.shape}: rel_l2={err:.3e} > {TOL}")

if pos != len(buf):
    raise AssertionError(f"trailing bytes in FFT oracle stream: {len(buf) - pos}")

print(
    f"SciPy FFT/RFFT/DCT oracle PASS "
    f"(fft={n_fft} max={max_fft_err:.2e}, rfft={n_rfft} max={max_rfft_err:.2e}, "
    f"dct={n_dct} max={max_dct_err:.2e}, batch={n_batch} max={max_batch_err:.2e})"
)
"#;

/// Run independent `scipy.fft` (`pocketfft`) differential checks across all transform families,
/// normalization conventions, length classes, and batched memory layouts.
pub(super) fn run_fft_scipy_oracles() -> Result<(), String> {
    let mut payload = Vec::new();
    let mut ws = Workspace::new();

    // 1. Complex 1D FFT & IFFT across all 42 specification lengths (including Bailey crossover).
    let fft_lengths: &[usize] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 24, 25, 27, 30, 31, 32, 45, 60, 64, 75,
        97, 120, 127, 128, 129, 256, 257, 360, 512, 997, 1000, 1024, 4096, 16384, 32768, 65536,
        65537,
    ];
    let norms = [FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward];
    let mut fft_cases: Vec<(usize, FftNorm)> = Vec::new();
    for (idx, &n) in fft_lengths.iter().enumerate() {
        if matches!(n, 16 | 17 | 60 | 1024) {
            for norm in norms {
                fft_cases.push((n, norm));
            }
        } else {
            fft_cases.push((n, norms[idx % 3]));
        }
    }

    push_u64(&mut payload, fft_cases.len() as u64);
    for &(n, norm) in &fft_cases {
        let plan = FftPlan::new(n).map_err(|e| format!("FftPlan({n}): {e}"))?;
        let x: Vec<Complex64> = (0..n)
            .map(|i| {
                let re = ((i * 19 + 5) % 97) as f64 * 0.037 - 1.75;
                let im = ((i * 11 + 3) % 89) as f64 * 0.041 - 1.80;
                Complex64::new(re, im)
            })
            .collect();
        let mut fwd = vec![Complex64::default(); n];
        let mut bwd = vec![Complex64::default(); n];
        plan.exec_into(FftDirection::Forward, norm, &x, &mut fwd, &mut ws)
            .map_err(|e| format!("fft({n}, {norm:?}): {e}"))?;
        plan.exec_into(FftDirection::Backward, norm, &x, &mut bwd, &mut ws)
            .map_err(|e| format!("ifft({n}, {norm:?}): {e}"))?;
        push_u64(&mut payload, norm_code(norm));
        push_complex_slice(&mut payload, &x);
        push_complex_slice(&mut payload, &fwd);
        push_complex_slice(&mut payload, &bwd);
    }

    // 2. Real 1D RFFT & IRFFT across even, odd smooth, prime, and large lengths.
    let rfft_lengths: &[usize] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17, 25, 27, 30, 31, 45, 64, 75, 97, 120, 128, 256,
        257, 512, 997, 1000, 1024, 4096, 16384,
    ];
    let mut rfft_cases: Vec<(usize, FftNorm)> = Vec::new();
    for (idx, &n) in rfft_lengths.iter().enumerate() {
        if matches!(n, 15..=17) {
            for norm in norms {
                rfft_cases.push((n, norm));
            }
        } else {
            rfft_cases.push((n, norms[idx % 3]));
        }
    }
    push_u64(&mut payload, rfft_cases.len() as u64);
    for &(n, norm) in &rfft_cases {
        let plan = RfftPlan::new(n).map_err(|e| format!("RfftPlan({n}): {e}"))?;
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 13 + 7) % 83) as f64 * 0.043 - 1.75)
            .collect();
        let mut spec = vec![Complex64::default(); plan.complex_len()];
        let mut back = vec![0.0_f64; n];
        plan.rfft_into(norm, &x, &mut spec, &mut ws)
            .map_err(|e| format!("rfft({n}, {norm:?}): {e}"))?;
        plan.irfft_into(norm, &spec, &mut back, &mut ws)
            .map_err(|e| format!("irfft({n}, {norm:?}): {e}"))?;
        push_u64(&mut payload, norm_code(norm));
        push_f64_slice(&mut payload, &x);
        push_complex_slice(&mut payload, &spec);
        push_f64_slice(&mut payload, &back);
    }

    // 3. 1D DCT-II / DCT-III / IDCT-II across even/odd/smooth/prime/large lengths and both norms.
    let dct_lengths: &[usize] = &[
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17, 24, 31, 32, 60, 64, 97, 128, 256, 257, 1000,
        1024, 4096,
    ];
    push_u64(&mut payload, (dct_lengths.len() * 2) as u64);
    for &n in dct_lengths {
        let plan = DctPlan::new(n).map_err(|e| format!("DctPlan({n}): {e}"))?;
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 7 + 11) % 79) as f64 * 0.049 - 1.9)
            .collect();
        for norm in [DctNorm::Backward, DctNorm::Ortho] {
            let mut d2 = vec![0.0_f64; n];
            let mut d3 = vec![0.0_f64; n];
            let mut id2 = vec![0.0_f64; n];
            plan.dct2_into(norm, &x, &mut d2, &mut ws)
                .map_err(|e| format!("dct2({n}, {norm:?}): {e}"))?;
            plan.dct3_into(norm, &x, &mut d3, &mut ws)
                .map_err(|e| format!("dct3({n}, {norm:?}): {e}"))?;
            plan.idct2_into(norm, &d2, &mut id2, &mut ws)
                .map_err(|e| format!("idct2({n}, {norm:?}): {e}"))?;
            push_u64(&mut payload, dct_norm_code(norm));
            push_f64_slice(&mut payload, &x);
            push_f64_slice(&mut payload, &d2);
            push_f64_slice(&mut payload, &d3);
            push_f64_slice(&mut payload, &id2);
        }
    }

    // 4. Batched ColMajor & RowMajor transforms (verifying 1T == 4T bitwise parity).
    let batch_specs: &[(usize, usize, bool)] = &[(64, 9, false), (60, 7, true), (97, 5, true)];
    push_u64(&mut payload, batch_specs.len() as u64);
    for &(n, ncols, row_major) in batch_specs {
        let fplan = FftPlan::new(n).map_err(|e| e.to_string())?;
        let rplan = RfftPlan::new(n).map_err(|e| e.to_string())?;
        let dplan = DctPlan::new(n).map_err(|e| e.to_string())?;
        let clen = rplan.complex_len();

        let in_re_cm = Mat::from_fn(n, ncols, |r, c| ((r * 7 + c * 11) % 53) as f64 * 0.05 - 1.2);
        let in_im_cm = Mat::from_fn(n, ncols, |r, c| ((r * 5 + c * 13) % 47) as f64 * 0.05 - 1.1);
        let in_re = if row_major {
            in_re_cm.to_row_major()
        } else {
            in_re_cm
        };
        let in_im = if row_major {
            in_im_cm.to_row_major()
        } else {
            in_im_cm
        };

        let mut fr_seq = if row_major {
            Mat::zeros_row_major(n, ncols)
        } else {
            Mat::zeros(n, ncols)
        };
        let mut fi_seq = if row_major {
            Mat::zeros_row_major(n, ncols)
        } else {
            Mat::zeros(n, ncols)
        };
        let mut fr_par = Mat::zeros(n, ncols);
        let mut fi_par = Mat::zeros(n, ncols);
        fplan
            .exec_batch_split_into(
                FftDirection::Forward,
                FftNorm::Backward,
                in_re.as_ref(),
                in_im.as_ref(),
                fr_seq.as_mut(),
                fi_seq.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        fplan
            .exec_batch_split_into(
                FftDirection::Forward,
                FftNorm::Backward,
                in_re.as_ref(),
                in_im.as_ref(),
                fr_par.as_mut(),
                fi_par.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        if !crate::oracles::check_bitwise_eq_mat(fr_seq.as_ref(), fr_par.as_ref())
            || !crate::oracles::check_bitwise_eq_mat(fi_seq.as_ref(), fi_par.as_ref())
        {
            return Err(format!(
                "FFT batch 1T vs 4T bitwise mismatch at ({n}x{ncols})"
            ));
        }

        let mut rr = if row_major {
            Mat::zeros_row_major(clen, ncols)
        } else {
            Mat::zeros(clen, ncols)
        };
        let mut ri = if row_major {
            Mat::zeros_row_major(clen, ncols)
        } else {
            Mat::zeros(clen, ncols)
        };
        let mut ir = if row_major {
            Mat::zeros_row_major(n, ncols)
        } else {
            Mat::zeros(n, ncols)
        };
        rplan
            .rfft_batch_split_into(
                FftNorm::Backward,
                in_re.as_ref(),
                rr.as_mut(),
                ri.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        rplan
            .irfft_batch_split_into(
                FftNorm::Backward,
                rr.as_ref(),
                ri.as_ref(),
                ir.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;

        let mut d2 = if row_major {
            Mat::zeros_row_major(n, ncols)
        } else {
            Mat::zeros(n, ncols)
        };
        let mut d3 = Mat::zeros(n, ncols);
        let mut id2 = Mat::zeros(n, ncols);
        dplan
            .dct2_batch_into(
                DctNorm::Ortho,
                in_re.as_ref(),
                d2.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        dplan
            .dct3_batch_into(
                DctNorm::Ortho,
                in_re.as_ref(),
                d3.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;
        dplan
            .idct2_batch_into(
                DctNorm::Ortho,
                d2.as_ref(),
                id2.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .map_err(|e| e.to_string())?;

        push_mat_col_major(&mut payload, &in_re);
        push_mat_col_major(&mut payload, &in_im);
        push_mat_col_major(&mut payload, &fr_seq);
        push_mat_col_major(&mut payload, &fi_seq);
        push_mat_col_major(&mut payload, &rr);
        push_mat_col_major(&mut payload, &ri);
        push_mat_col_major(&mut payload, &ir);
        push_mat_col_major(&mut payload, &d2);
        push_mat_col_major(&mut payload, &d3);
        push_mat_col_major(&mut payload, &id2);
    }

    super::run_python_oracle(FFT_SCIPY_PY, &payload, "SciPy FFT/RFFT/DCT oracle")
}
