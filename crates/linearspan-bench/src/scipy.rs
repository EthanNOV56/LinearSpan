//! Send exact binary64 fixtures to an independent NumPy/SciPy process.

use std::io::Write;
use std::process::{Command, Stdio};

use linearspan::dense::{
    khatri_rao, kronecker, solve_discrete_lyapunov, solve_discrete_sylvester, woodbury_update,
};
use linearspan::{
    BandedCholesky, Cholesky, ColPivQr, Complex64, GenSymEig, Lu, Mat, MatRef, Par, RealSchur,
    SparseCholesky, SymEig, ThinSvd, Workspace, banded_spd_trace_ainv_b, blas, real_eigenvalues,
    solve_spd_cg_into,
};

use crate::data::{
    build_grid_laplacian_2d, build_hp_filter_bands, gen_col, gen_dense, gen_invertible, gen_spd,
    gen_symmetric, ls_to_faer,
};

// Each record is (rows: u64, cols: u64, row-major f64 values), little endian.
// The receiver independently checks every shape and rejects non-finite values.
#[derive(Default)]
pub(crate) struct Fixtures(Vec<u8>);

impl Fixtures {
    fn shape(&mut self, rows: usize, cols: usize) {
        self.0.extend((rows as u64).to_le_bytes());
        self.0.extend((cols as u64).to_le_bytes());
    }

    pub(crate) fn vector(&mut self, data: &[f64]) {
        self.shape(data.len(), 1);
        self.0.extend(data.iter().flat_map(|x| x.to_le_bytes()));
    }

    pub(crate) fn matrix(&mut self, a: MatRef<'_, f64>) {
        self.shape(a.nrows(), a.ncols());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                self.0.extend(a[(i, j)].to_le_bytes());
            }
        }
    }

    fn dense(&mut self) -> linearspan::Result<()> {
        let n = 24;
        let general = gen_invertible(n, 401);
        let spd = gen_spd(n, 301);
        let b = gen_col(n, 302);
        self.vector(b.as_slice());
        for scale in [1e-200, 1.0, 1e200] {
            // Rotate rows to exercise partial pivoting and determinant parity.
            let a = Mat::from_fn(n, n, |i, j| general[((i + 1) % n, j)] * scale);
            let lu = Lu::factor(a.as_ref())?;
            self.matrix(a.as_ref());
            self.vector(lu.solve(b.as_ref())?.as_slice());
            let (sign, log_abs) = lu.log_abs_det();
            self.vector(&[sign, log_abs]);

            let h = Mat::from_fn(n, n, |i, j| spd[(i, j)] * scale);
            let chol = Cholesky::factor(h.as_ref())?;
            self.matrix(h.as_ref());
            self.vector(chol.solve(b.as_ref())?.as_slice());
            self.matrix(chol.inverse()?.as_ref());
            self.vector(&[chol.log_det()]);
        }

        for (m, n, seed) in [(64, 48, 601), (160, 140, 602), (20, 31, 603)] {
            let a = gen_dense(m, n, seed);
            let b = gen_col(m, 502);
            self.matrix(a.as_ref());
            self.vector(b.as_slice());
            if m >= n {
                let qr = ColPivQr::factor_equilibrated(a.as_ref())?;
                self.vector(qr.solve_ls(b.as_ref())?.as_slice());
            }
            let svd = ThinSvd::factor_thin(a.as_ref())?;
            self.vector(svd.singular_values());
            self.matrix(svd.u());
            self.matrix(svd.v());
            self.vector(svd.solve_ls(b.as_ref(), None)?.as_slice());
            self.matrix(blas::gemm(a.as_ref().transpose(), a.as_ref(), Par::Seq)?.as_ref());
        }
        Ok(())
    }

    fn spectra(&mut self) -> linearspan::Result<()> {
        for n in [64, 160] {
            let a = gen_symmetric(n, 651);
            let eig = SymEig::factor(a.as_ref())?;
            self.matrix(a.as_ref());
            self.vector(eig.eigenvalues());
            self.matrix(eig.eigenvectors());
        }
        let a = gen_symmetric(64, 701);
        let b = gen_spd(64, 702);
        let eig = GenSymEig::factor(a.as_ref(), b.as_ref())?;
        self.matrix(a.as_ref());
        self.matrix(b.as_ref());
        self.vector(eig.eigenvalues());
        self.matrix(eig.eigenvectors());

        let a = gen_dense(48, 48, 801);
        let schur = RealSchur::factor(a.as_ref())?;
        self.matrix(a.as_ref());
        self.matrix(schur.z());
        self.matrix(schur.t());
        self.roots(schur.eigenvalues());

        // Duplicated SPD blocks give repeated eigenvalues and singular values.
        // Split every pair by an exact power of two in the second fixture.
        let block = gen_spd(64, 802);
        for gap in [0.0, 2.0_f64.powi(-34)] {
            let a = Mat::from_fn(128, 128, |i, j| {
                if i / 64 != j / 64 {
                    return 0.0;
                }
                block[(i % 64, j % 64)] + if i == j && i >= 64 { gap } else { 0.0 }
            });
            let eig = SymEig::factor(a.as_ref())?;
            let svd = ThinSvd::factor_thin(a.as_ref())?;
            self.matrix(a.as_ref());
            self.vector(eig.eigenvalues());
            self.matrix(eig.eigenvectors());
            self.vector(svd.singular_values());
            self.matrix(svd.u());
            self.matrix(svd.v());
        }
        Ok(())
    }

    // A large cluster keeps hundreds of interlaced poles active in
    // the final merge. The small repeated-block cases deflate too early
    // to exercise that product. SciPy receives the actual rounded input.
    fn clustered_svd(&mut self) -> Result<(), String> {
        let n = 1024;
        let basis = |seed| {
            ls_to_faer(gen_dense(n, n, seed).as_ref())
                .qr()
                .compute_thin_Q()
        };
        let mut q = basis(1424);
        let v = basis(1444);
        for j in 0..n {
            let sigma = 1.0 + j as f64 * 1e-11;
            for i in 0..n {
                q[(i, j)] *= sigma;
            }
        }
        let input = &q * v.transpose();
        let a = Mat::from_fn(n, n, |i, j| input[(i, j)]);
        let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).map_err(|e| e.to_string())?;
        let parallel = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Threads(4))
            .map_err(|e| e.to_string())?;
        if !crate::oracles::check_bitwise_eq_slice(
            svd.singular_values(),
            parallel.singular_values(),
        ) || !crate::oracles::check_bitwise_eq_mat(svd.u(), parallel.u())
            || !crate::oracles::check_bitwise_eq_mat(svd.v(), parallel.v())
        {
            return Err("clustered SVD changed across thread budgets".into());
        }
        self.matrix(a.as_ref());
        self.vector(svd.singular_values());
        self.matrix(svd.u());
        self.matrix(svd.v());
        Ok(())
    }

    fn matrix_equations(&mut self) -> linearspan::Result<()> {
        let zero = Mat::zeros(2, 2);
        let tiny = Mat::from_fn(2, 2, |i, j| if (i, j) == (0, 1) { 1e-200 } else { 0.0 });
        let raw = gen_dense(64, 64, 811);
        let stable = Mat::from_fn(64, 64, |i, j| raw[(i, j)] / 16.0);
        for (a, q) in [(zero, tiny), (stable, gen_spd(64, 812))] {
            self.matrix(a.as_ref());
            self.matrix(q.as_ref());
            self.matrix(solve_discrete_lyapunov(a.as_ref(), q.as_ref())?.as_ref());
        }

        // Triangular factors fix the spectral radius product at 1/8 or 3/2.
        // The second pair forces the small-system Kronecker fallback.
        for (m, n, diagonal) in [(9, 5, 0.25), (3, 4, 3.0)] {
            let a = Mat::from_fn(m, m, |i, j| match j.checked_sub(i) {
                Some(0) => diagonal,
                Some(1) => 0.125,
                _ => 0.0,
            });
            let b = Mat::from_fn(n, n, |i, j| match i.checked_sub(j) {
                Some(0) => 0.5,
                Some(1) => -0.0625,
                _ => 0.0,
            });
            let c = gen_dense(m, n, 813);
            let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref())?;
            for mat in [&a, &b, &c, &x] {
                self.matrix(mat.as_ref());
            }
        }

        let a = gen_invertible(17, 814);
        let c = gen_invertible(3, 815);
        let u = gen_dense(17, 3, 816);
        let v = gen_dense(3, 17, 817);
        let a_inv = Lu::factor(a.as_ref())?.inverse()?;
        let c_inv = Lu::factor(c.as_ref())?.inverse()?;
        let x = woodbury_update(a_inv.as_ref(), u.as_ref(), c_inv.as_ref(), v.as_ref())?;
        for mat in [&a, &u, &c, &v, &x] {
            self.matrix(mat.as_ref());
        }

        let b = gen_dense(5, 3, 818);
        self.matrix(b.as_ref());
        self.matrix(kronecker(v.as_ref(), b.as_ref())?.as_ref());
        self.matrix(khatri_rao(u.as_ref(), b.as_ref())?.as_ref());
        Ok(())
    }

    fn roots(&mut self, ev: &[Complex64]) {
        self.vector(&ev.iter().map(|z| z.re).collect::<Vec<_>>());
        self.vector(&ev.iter().map(|z| z.im).collect::<Vec<_>>());
    }

    // Keep the operands in the stream so the receiver can check the exact
    // binary64 problem independently of the algorithms used to solve it.
    fn analytic(&mut self) -> Result<(), String> {
        for n in [2, 3] {
            for p in [32, 600, 1023] {
                let mut a = Mat::zeros(n, n);
                a[(n - 2, n - 1)] = 2.0_f64.powi(p);
                a[(n - 1, n - 2)] = -2.0_f64.powi(2 - p);
                if n == 3 {
                    a[(0, 0)] = 3.0;
                    a[(0, 1)] = 1.0;
                    a[(0, 2)] = -1.0;
                }
                let schur = RealSchur::factor(a.as_ref())
                    .map_err(|e| format!("RealSchur n={n} p={p}: {e}"))?;
                let values = real_eigenvalues(a.as_ref())
                    .map_err(|e| format!("real_eigenvalues n={n} p={p}: {e}"))?;
                self.matrix(a.as_ref());
                self.matrix(schur.z());
                self.matrix(schur.t());
                self.roots(schur.eigenvalues());
                self.roots(&values);
            }
        }

        let one = Mat::identity(1, 1);
        for p in [27, 52] {
            let gap = 2.0_f64.powi(-p);
            let a = Mat::from_fn(1, 1, |_, _| 1.0 + gap);
            let b = Mat::from_fn(1, 1, |_, _| 1.0 - gap);
            let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), one.as_ref())
                .map_err(|e| format!("Sylvester p={p}: {e}"))?;
            for mat in [&a, &b, &one, &x] {
                self.matrix(mat.as_ref());
            }
        }

        let identity = Mat::identity(2, 2);
        let v = Mat::from_fn(1, 2, |_, j| identity[(0, j)]);
        for p in [54, 600, 1023] {
            let u = Mat::from_fn(2, 1, |i, _| if i == 0 { 2.0_f64.powi(p) } else { 0.0 });
            let x = woodbury_update(identity.as_ref(), u.as_ref(), one.as_ref(), v.as_ref())
                .map_err(|e| format!("Woodbury p={p}: {e}"))?;
            for mat in [&identity, &u, &one, &v, &x] {
                self.matrix(mat.as_ref());
            }
        }

        let panel = [[1.0, 0.0], [2.0_f64.powi(-300), 2.0_f64.powi(600)]];
        let weights = [1.0, 2.0_f64.powi(-800)];
        for swap in [0, 1] {
            let x = Mat::from_fn(2, 2, |i, j| panel[i][j ^ swap]);
            let mut gram = Mat::zeros(2, 2);
            blas::gram_xtwx_into(
                gram.as_mut(),
                x.as_ref(),
                &weights,
                Par::Seq,
                &mut Workspace::new(),
            )
            .map_err(|e| format!("weighted Gram swap={swap}: {e}"))?;
            self.matrix(x.as_ref());
            self.vector(&weights);
            self.matrix(gram.as_ref());
        }
        for sign in [-1, 1] {
            let v = [2.0_f64.powi(sign * 600)];
            let m = Mat::from_fn(1, 1, |_, _| 2.0_f64.powi(-sign * 800));
            let q = blas::quad_form(&v, m.as_ref())
                .map_err(|e| format!("quad_form sign={sign}: {e}"))?;
            self.vector(&v);
            self.matrix(m.as_ref());
            self.vector(&[q]);
        }
        let tiny = f64::from_bits(1);
        let max = f64::MAX;
        for (diagonal, rhs) in [
            ([1., 1.], [max, tiny]),
            ([tiny, max], [tiny, -max]),
            ([1e-308, 1e308], [1., -1.]),
            ([1e308, 1e-308], [-1., 1.]),
        ] {
            let a = Mat::from_fn(2, 2, |i, j| if i == j { diagonal[i] } else { 0. });
            let b = linearspan::Col::from_slice(&rhs);
            let svd = ThinSvd::factor_thin(a.as_ref()).map_err(|e| e.to_string())?;
            let eig = SymEig::factor(a.as_ref()).map_err(|e| e.to_string())?;
            let x = svd
                .solve_ls(b.as_ref(), Some(0.))
                .map_err(|e| e.to_string())?;
            self.vector(&diagonal);
            self.vector(&rhs);
            self.vector(svd.singular_values());
            self.vector(eig.eigenvalues());
            self.vector(x.as_slice());
            if diagonal.iter().all(|x| x.recip().is_finite()) {
                self.matrix(svd.pinv(Some(0.)).map_err(|e| e.to_string())?.as_ref());
            }
        }
        Ok(())
    }

    fn structured(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let n = 120;
        let (d0, d1, d2) = build_hp_filter_bands(n, 1600.0);
        let rhs = gen_col(n, 901);
        let chol = BandedCholesky::factor(&[&d0, &d1, &d2])?;
        self.vector(&d0);
        self.vector(&d1);
        self.vector(&d2);
        self.vector(rhs.as_slice());
        self.vector(&chol.solve(rhs.as_slice())?);
        self.vector(&[banded_spd_trace_ainv_b(&chol, &[&vec![1.0; n]])?]);

        let n = 47;
        for width in [1, 2, 3, 5] {
            // Strictly diagonally dominant A and zero-diagonal B isolate
            // the off-diagonal contributions to the Takahashi trace.
            let mut a = vec![vec![4.0; n]];
            let mut b = vec![vec![0.0; n]];
            for k in 1..=width {
                a.push(
                    (0..n - k)
                        .map(|i| -0.1 - ((i + k) % 7) as f64 * 0.02)
                        .collect(),
                );
                b.push(
                    (0..n - k)
                        .map(|i| 0.5 + ((2 * i + k) % 11) as f64 * 0.1)
                        .collect(),
                );
            }
            for band in a.iter().chain(&b) {
                self.vector(band);
            }
            let a: Vec<_> = a.iter().map(Vec::as_slice).collect();
            let b: Vec<_> = b.iter().map(Vec::as_slice).collect();
            let chol = BandedCholesky::factor(&a)?;
            self.vector(&[banded_spd_trace_ainv_b(&chol, &b)?]);
        }

        let (grid, _) = build_grid_laplacian_2d(10, 0.05)?;
        let rhs = gen_col(100, 1001);
        self.vector(&grid.to_dense_row_major()?);
        self.vector(rhs.as_slice());
        self.vector(&SparseCholesky::factor(&grid)?.solve(rhs.as_slice())?);
        let mut x = [0.0; 100];
        let mut scratch = Workspace::new();
        solve_spd_cg_into(
            grid.as_view(),
            rhs.as_slice(),
            &mut x,
            1e-12,
            2000,
            &mut scratch,
        )?;
        self.vector(&x);
        Ok(())
    }
}

pub(crate) fn run() -> Result<bool, String> {
    let mut fixtures = Fixtures::default();
    fixtures
        .dense()
        .map_err(|e| format!("dense fixtures: {e}"))?;
    fixtures
        .spectra()
        .map_err(|e| format!("spectral fixtures: {e}"))?;
    fixtures.clustered_svd()?;
    fixtures
        .matrix_equations()
        .map_err(|e| format!("matrix equation fixtures: {e}"))?;
    fixtures
        .structured()
        .map_err(|e| format!("structured fixtures: {e}"))?;

    crate::nist::append_filip(&mut fixtures)?;
    fixtures.analytic()?;

    let mut child = Command::new("python3")
        .args(["-c", include_str!("../../../tools/scipy_oracles.py")])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("starting python3 with NumPy/SciPy: {e}"))?;
    let sent = child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("missing stdin"))
        .and_then(|mut pipe| pipe.write_all(&fixtures.0));
    let status = child
        .wait()
        .map_err(|e| format!("waiting for python3: {e}"))?;
    if !status.success() {
        return Err(format!("NumPy/SciPy oracle suite failed ({status})"));
    }
    sent.map_err(|e| format!("sending fixtures to python3: {e}"))?;
    Ok(true)
}
