#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod bailey;
mod bluestein;
mod dct;
mod plan;
mod real;
mod scale;
mod simd;
mod stockham;
mod twiddle;

pub use dct::{DctNorm, DctPlan, dct_workspace_bytes, dct2, dct3, idct2};
pub use plan::{FftDirection, FftNorm, FftPlan, fft, fft_workspace_bytes, ifft};
pub use real::{RfftPlan, irfft, rfft, rfft_workspace_bytes};
pub use twiddle::next_smooth_len;

#[cfg(test)]
mod tests {
    use linearspan_core::{Complex64, Error, Mat, Par, Workspace};

    use crate::{
        DctNorm, DctPlan, FftDirection, FftNorm, FftPlan, RfftPlan, dct_workspace_bytes, dct2,
        dct3, fft, fft_workspace_bytes, idct2, ifft, irfft, next_smooth_len, rfft,
        rfft_workspace_bytes,
    };

    fn direct_dft(x: &[Complex64], sign: f64) -> Vec<Complex64> {
        let n = x.len();
        let mut out = vec![Complex64::new(0.0, 0.0); n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut rr = 0.0_f64;
            let mut ri = 0.0_f64;
            for (j, &xj) in x.iter().enumerate() {
                let (c, s_raw) = crate::twiddle::sincos_2pi_ratio(((k * j) % n) as u64, n as u64);
                let s = sign * s_raw;
                rr += xj.re * c - xj.im * s;
                ri += xj.re * s + xj.im * c;
            }
            *slot = Complex64::new(rr, ri);
        }
        out
    }

    fn rel_l2_err_complex(a: &[Complex64], b: &[Complex64]) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (x, y) in a.iter().zip(b.iter()) {
            let dr = x.re - y.re;
            let di = x.im - y.im;
            num += dr * dr + di * di;
            den += y.re * y.re + y.im * y.im;
        }
        (num / den.max(1e-300)).sqrt()
    }

    fn rel_l2_err_real(a: &[f64], b: &[f64]) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x - y;
            num += d * d;
            den += y * y;
        }
        (num / den.max(1e-300)).sqrt()
    }

    #[test]
    fn complex_fft_matches_direct_dft_parseval_and_roundtrip() {
        let lengths: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 64, 120]
        } else {
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 24, 25, 27, 30, 31, 32, 45, 60,
                64, 75, 97, 120, 127, 128,
            ]
        };
        let mut ws = Workspace::new();
        for &n in lengths {
            let plan = FftPlan::new(n).unwrap();
            assert_eq!(plan.len(), n);
            assert!(fft_workspace_bytes(n).unwrap() >= plan.workspace_bytes().unwrap());

            let x: Vec<Complex64> = (0..n)
                .map(|i| {
                    Complex64::new(
                        ((i * 19 + 5) % 31) as f64 * 0.13 - 1.7,
                        ((i * 11 + 3) % 29) as f64 * 0.11 - 1.2,
                    )
                })
                .collect();

            let expected = direct_dft(&x, -1.0);
            let got = fft(&x).unwrap();
            assert!(
                rel_l2_err_complex(&got, &expected) <= 1e-13,
                "FFT error exceeded 1e-13 at n={n}"
            );

            // Round-trip IFFT(FFT(x)) == x.
            let back = ifft(&got).unwrap();
            assert!(
                rel_l2_err_complex(&back, &x) <= 1e-13,
                "IFFT(FFT) mismatch at n={n}"
            );

            // Parseval identity under FftNorm::Ortho: ||X||_2 == ||x||_2.
            let mut ortho = vec![Complex64::default(); n];
            plan.exec_into(
                FftDirection::Forward,
                FftNorm::Ortho,
                &x,
                &mut ortho,
                &mut ws,
            )
            .unwrap();
            let norm_x: f64 = x
                .iter()
                .map(|c| c.re * c.re + c.im * c.im)
                .sum::<f64>()
                .sqrt();
            let norm_o: f64 = ortho
                .iter()
                .map(|c| c.re * c.re + c.im * c.im)
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm_o - norm_x).abs() / norm_x.max(1.0) <= 1e-13,
                "Parseval failed at n={n}"
            );

            // Split in-place and interleaved in-place match out-of-place.
            let mut ip = x.clone();
            plan.exec_in_place(FftDirection::Forward, FftNorm::Backward, &mut ip, &mut ws)
                .unwrap();
            assert!(rel_l2_err_complex(&ip, &got) <= 1e-14);

            let mut sr: Vec<f64> = x.iter().map(|c| c.re).collect();
            let mut si: Vec<f64> = x.iter().map(|c| c.im).collect();
            plan.exec_split_in_place(
                FftDirection::Forward,
                FftNorm::Backward,
                &mut sr,
                &mut si,
                &mut ws,
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(sr[i].to_bits(), got[i].re.to_bits());
                assert_eq!(si[i].to_bits(), got[i].im.to_bits());
            }
        }
    }

    #[test]
    fn circular_convolution_theorem_holds() {
        for &n in &[8_usize, 15, 17, 64] {
            let a: Vec<Complex64> = (0..n)
                .map(|i| Complex64::new((i as f64 + 1.0) * 0.25, -((i % 5) as f64) * 0.1))
                .collect();
            let b: Vec<Complex64> = (0..n)
                .map(|i| Complex64::new(((i * 3) % 7) as f64 * 0.2 - 0.5, (i % 3) as f64 * 0.15))
                .collect();
            let fa = fft(&a).unwrap();
            let fb = fft(&b).unwrap();
            let prod: Vec<Complex64> = fa.iter().zip(fb.iter()).map(|(&u, &v)| u * v).collect();
            let conv = ifft(&prod).unwrap();

            let mut direct = vec![Complex64::new(0.0, 0.0); n];
            for k in 0..n {
                let mut acc = Complex64::new(0.0, 0.0);
                for j in 0..n {
                    acc = acc + a[j] * b[(k + n - j) % n];
                }
                direct[k] = acc;
            }
            assert!(rel_l2_err_complex(&conv, &direct) <= 1e-13);
        }
    }

    #[test]
    fn rfft_and_irfft_even_odd_smooth_and_prime_roundtrip() {
        let lengths: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 25]
        } else {
            &[
                1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 25, 27, 30, 31, 45, 64, 75, 97,
            ]
        };
        let mut ws = Workspace::new();
        for &n in lengths {
            let plan = RfftPlan::new(n).unwrap();
            assert_eq!(plan.real_len(), n);
            assert_eq!(plan.complex_len(), n / 2 + 1);
            assert!(rfft_workspace_bytes(n).unwrap() >= plan.workspace_bytes().unwrap());

            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 13 + 7) % 23) as f64 * 0.17 - 1.3)
                .collect();
            let xc: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
            let full = fft(&xc).unwrap();
            let spec = rfft(&x).unwrap();
            assert_eq!(spec.len(), n / 2 + 1);
            assert!(
                rel_l2_err_complex(&spec, &full[..n / 2 + 1]) <= 1e-13,
                "RFFT vs FFT mismatch at n={n}"
            );

            let back = irfft(&spec, n).unwrap();
            assert!(
                rel_l2_err_real(&back, &x) <= 1e-13,
                "IRFFT(RFFT) mismatch at n={n}"
            );

            // Check all three FftNorm modes round-trip cleanly.
            for norm in [FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
                let mut sp = vec![Complex64::default(); plan.complex_len()];
                let mut rt = vec![0.0; n];
                plan.rfft_into(norm, &x, &mut sp, &mut ws).unwrap();
                plan.irfft_into(norm, &sp, &mut rt, &mut ws).unwrap();
                assert!(
                    rel_l2_err_real(&rt, &x) <= 1e-13,
                    "norm {norm:?} failed at n={n}"
                );
            }
        }
    }

    #[test]
    fn dct2_dct3_idct2_roundtrip_and_orthogonality() {
        let lengths: &[usize] = if cfg!(miri) {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15, 16, 17, 24, 31, 32, 64]
        };
        for &n in lengths {
            let plan = DctPlan::new(n).unwrap();
            assert_eq!(plan.len(), n);
            assert!(dct_workspace_bytes(n).unwrap() >= plan.workspace_bytes().unwrap());

            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 7 + 3) % 19) as f64 * 0.2 - 1.1)
                .collect();
            for norm in [DctNorm::Backward, DctNorm::Ortho] {
                let y = dct2(&x, norm).unwrap();
                let back = idct2(&y, norm).unwrap();
                assert!(
                    rel_l2_err_real(&back, &x) <= 1e-13,
                    "IDCT2(DCT2) failed for {norm:?} at n={n}"
                );
                if norm == DctNorm::Ortho {
                    let y3 = dct3(&y, norm).unwrap();
                    assert!(rel_l2_err_real(&y3, &x) <= 1e-13);
                    // Parseval / norm preservation for orthogonal DCT-II.
                    let nx: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let ny: f64 = y.iter().map(|v| v * v).sum::<f64>().sqrt();
                    assert!((nx - ny).abs() / nx.max(1.0) <= 1e-13);
                }
            }
        }

        // Verify explicit Q^T * Q = I for orthogonal DCT-II matrix of order 8 and 9.
        for &n in &[8_usize, 9] {
            let mut cols = Vec::with_capacity(n);
            for j in 0..n {
                let mut e = vec![0.0; n];
                e[j] = 1.0;
                cols.push(dct2(&e, DctNorm::Ortho).unwrap());
            }
            for (i, ci) in cols.iter().enumerate() {
                for (j, cj) in cols.iter().enumerate() {
                    let dot: f64 = ci.iter().zip(cj.iter()).map(|(&a, &b)| a * b).sum();
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - target).abs() <= 1e-13,
                        "Q^T Q[{i},{j}] = {dot} at n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_scales_and_non_mutating_fail_closed_errors() {
        let mut ws = Workspace::new();

        // 1. Subnormal input down to f64::from_bits(1) round-trips accurately.
        let tiny = f64::from_bits(1);
        let sub_in = [
            Complex64::new(4.0 * tiny, 0.0),
            Complex64::new(-2.0 * tiny, 2.0 * tiny),
            Complex64::new(0.0, -4.0 * tiny),
            Complex64::new(2.0 * tiny, 2.0 * tiny),
        ];
        let f_sub = fft(&sub_in).unwrap();
        let b_sub = ifft(&f_sub).unwrap();
        for (a, b) in sub_in.iter().zip(b_sub.iter()) {
            assert!((a.re - b.re).abs() <= 2.0 * tiny);
            assert!((a.im - b.im).abs() <= 2.0 * tiny);
        }

        // 2. ifft([1e308; 16]) stays finite and exact (normalizes in working units before rescaling).
        let big_len = if cfg!(miri) { 16 } else { 1024 };
        let big_in = vec![Complex64::new(1e308, 0.0); big_len];
        let big_ifft = ifft(&big_in).unwrap();
        assert!(big_ifft[0].re.is_finite());
        assert!((big_ifft[0].re - 1e308).abs() / 1e308 <= 1e-13);

        // 3. fft([1e308; 16]) overflows -> NumericalInstability without mutating sentinel output.
        let plan_big = FftPlan::new(big_len).unwrap();
        let sentinel = Complex64::new(-1234.5, 6789.25);
        let mut out_big = vec![sentinel; big_len];
        let err = plan_big.exec_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &big_in,
            &mut out_big,
            &mut ws,
        );
        assert!(matches!(err, Err(Error::NumericalInstability { .. })));
        assert!(out_big.iter().all(|&v| v == sentinel));

        // 4. ifft([from_bits(1), 0, 0, 0]) underflows identically to zero -> NumericalInstability
        //    without mutating sentinel output.
        let plan4 = FftPlan::new(4).unwrap();
        let tiny_in = [
            Complex64::new(tiny, 0.0),
            Complex64::default(),
            Complex64::default(),
            Complex64::default(),
        ];
        let mut out4 = vec![sentinel; 4];
        let err_u = plan4.exec_into(
            FftDirection::Backward,
            FftNorm::Backward,
            &tiny_in,
            &mut out4,
            &mut ws,
        );
        assert!(matches!(err_u, Err(Error::NumericalInstability { .. })));
        assert!(out4.iter().all(|&v| v == sentinel));

        // 5. Non-finite inputs fail closed without mutating sentinel outputs (FFT, RFFT, IRFFT, DCT).
        let nan_in = [
            Complex64::new(1.0, 0.0),
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
        ];
        let err_nan = plan4.exec_into(
            FftDirection::Forward,
            FftNorm::Backward,
            &nan_in,
            &mut out4,
            &mut ws,
        );
        assert_eq!(
            err_nan,
            Err(Error::NonFiniteInput {
                name: "input".to_owned(),
                index: 1,
            })
        );
        assert!(out4.iter().all(|&v| v == sentinel));

        // IRFFT rejects non-finite in_im[0] (even though Hermitian projection zeroes it).
        let rplan4 = RfftPlan::new(4).unwrap();
        let mut rout4 = [99.0_f64; 4];
        let err_irfft = rplan4.irfft_split_into(
            FftNorm::Backward,
            &[1.0, 2.0, 3.0],
            &[f64::INFINITY, 0.0, 0.0],
            &mut rout4,
            &mut ws,
        );
        assert_eq!(
            err_irfft,
            Err(Error::NonFiniteInput {
                name: "in_im".to_owned(),
                index: 0,
            })
        );
        assert_eq!(rout4, [99.0; 4]);

        // Zero-length plans rejected cleanly.
        assert!(matches!(FftPlan::new(0), Err(Error::InvalidInput { .. })));
        assert!(matches!(RfftPlan::new(0), Err(Error::InvalidInput { .. })));
        assert!(matches!(DctPlan::new(0), Err(Error::InvalidInput { .. })));
        assert!(next_smooth_len(0).is_err());
    }

    #[test]
    fn scalar_vs_simd_and_batched_par_determinism() {
        let mut ws = Workspace::new();
        // Verify 0-ULP scalar vs active SIMD Stockham stage parity across radices 2, 3, 4, 5
        // and both 1D and multi-column batched layouts (including unaligned tails).
        for &n in &[16_usize, 24, 30, 60] {
            let (radices, rem) = crate::twiddle::factor_smooth_radices(n);
            assert_eq!(rem, 1);
            let stages = crate::twiddle::build_stockham_stages(n, &radices);
            let src_re: Vec<f64> = (0..n).map(|i| (i as f64) * 0.13 - 2.0).collect();
            let src_im: Vec<f64> = (0..n).map(|i| -((i * 3) as f64) * 0.07 + 1.5).collect();
            for stage in &stages {
                let mut ref_re = vec![0.0; n];
                let mut ref_im = vec![0.0; n];
                let mut got_re = vec![0.0; n];
                let mut got_im = vec![0.0; n];
                crate::stockham::stockham_stage_1d_scalar(
                    stage,
                    &src_re,
                    &src_im,
                    &mut ref_re,
                    &mut ref_im,
                );
                crate::simd::stockham_stage_1d(stage, &src_re, &src_im, &mut got_re, &mut got_im);
                for i in 0..n {
                    assert_eq!(got_re[i].to_bits(), ref_re[i].to_bits());
                    assert_eq!(got_im[i].to_bits(), ref_im[i].to_bits());
                }
            }
        }

        // Batched ColMajor & RowMajor 0-ULP parity between Par::Seq and Par::Threads(4)
        // across odd and SIMD-aligned column counts.
        let n = if cfg!(miri) { 16 } else { 64 };
        let plan = FftPlan::new(n).unwrap();
        let col_counts: &[usize] = if cfg!(miri) {
            &[1, 3, 5]
        } else {
            &[1, 3, 4, 7, 8, 9, 33]
        };
        for &ncols in col_counts {
            let in_re_cm =
                Mat::from_fn(n, ncols, |r, c| ((r * 7 + c * 11) % 29) as f64 * 0.1 - 1.2);
            let in_im_cm =
                Mat::from_fn(n, ncols, |r, c| ((r * 5 + c * 13) % 23) as f64 * 0.1 - 0.9);
            let in_re_rm = in_re_cm.to_row_major();
            let in_im_rm = in_im_cm.to_row_major();

            let mut seq_re = Mat::zeros(n, ncols);
            let mut seq_im = Mat::zeros(n, ncols);
            plan.exec_batch_split_into(
                FftDirection::Forward,
                FftNorm::Backward,
                in_re_cm.as_ref(),
                in_im_cm.as_ref(),
                seq_re.as_mut(),
                seq_im.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();

            let mut par_re = Mat::zeros(n, ncols);
            let mut par_im = Mat::zeros(n, ncols);
            plan.exec_batch_split_into(
                FftDirection::Forward,
                FftNorm::Backward,
                in_re_cm.as_ref(),
                in_im_cm.as_ref(),
                par_re.as_mut(),
                par_im.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            let mut rm_re = Mat::zeros_row_major(n, ncols);
            let mut rm_im = Mat::zeros_row_major(n, ncols);
            plan.exec_batch_split_into(
                FftDirection::Forward,
                FftNorm::Backward,
                in_re_rm.as_ref(),
                in_im_rm.as_ref(),
                rm_re.as_mut(),
                rm_im.as_mut(),
                Par::Threads(4),
                &mut ws,
            )
            .unwrap();

            for c in 0..ncols {
                for r in 0..n {
                    assert_eq!(par_re[(r, c)].to_bits(), seq_re[(r, c)].to_bits());
                    assert_eq!(par_im[(r, c)].to_bits(), seq_im[(r, c)].to_bits());
                    assert_eq!(rm_re[(r, c)].to_bits(), seq_re[(r, c)].to_bits());
                    assert_eq!(rm_im[(r, c)].to_bits(), seq_im[(r, c)].to_bits());
                }
            }
        }
    }
}
