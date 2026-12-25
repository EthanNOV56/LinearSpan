//! Send exact binary64 fixtures to an independent NumPy/SciPy process.

use std::io::Write;
use std::process::{Command, Stdio};

use linearspan::dense::{
    khatri_rao, kronecker, solve_discrete_lyapunov, solve_discrete_sylvester, woodbury_update,
};
use linearspan::{
    BandedCholesky, Cholesky, Col, ColPivQr, Complex64, CscMat, EquilibratedCholesky,
    EquilibratedLu, GenSymEig, GivensQrState, LowRankPlusDiag, Lu, Mat, MatRef, Par, RealSchur,
    SparseCholesky, SymEig, SymbolicSparseCholesky, ThinSvd, UnpivotedQr, WeightedMgsBasis,
    Workspace, banded_spd_trace_ainv_b, blas, cholesky_packed_lower_in_place, durbin_toeplitz_into,
    merge_triangular_qr_into, packed_lower_len, real_eigenvalues, solve_spd_cg_into,
    solve_spd_cg_op_into, solve_spd_cg_op_unpreconditioned_into, solve_symmetric_toeplitz,
    solve_symmetric_toeplitz_into, sparse_spd_trace_ainv_b_with_workspace, spmv_csc_into,
    trsv_packed_lower_in_place, trsv_packed_lower_t_in_place, update_triangular_qr_panel_in_place,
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

    fn v014_scipy(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut ws = Workspace::new();

        // 1. UnpivotedQr: tall, square, wide, and rank-deficient.
        for (idx, (m, n, rank_def)) in [
            (48_usize, 20_usize, false),
            (32, 32, false),
            (18, 30, false),
            (30, 12, true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut a = gen_dense(m, n, 1001 + idx as u64);
            if rank_def {
                for i in 0..m {
                    a[(i, 10)] = a[(i, 0)] + 2.0 * a[(i, 1)];
                    a[(i, 11)] = -0.5 * a[(i, 3)];
                }
            }
            let rhs = gen_dense(m, 5, 1011 + idx as u64);
            let qr = UnpivotedQr::factor(a.as_ref())?;
            let k = m.min(n);
            let s0 = k / 2;
            let q_full = qr.q_cols(0..m)?;
            let q_slice = qr.q_cols(s0..m)?;
            let mut q_rhs = rhs.clone();
            qr.apply_q_left_in_place(q_rhs.as_mut(), &mut ws)?;
            let mut qt_rhs = rhs.clone();
            qr.apply_q_transpose_left_in_place(qt_rhs.as_mut(), &mut ws)?;

            self.matrix(a.as_ref());
            self.matrix(rhs.as_ref());
            self.matrix(qr.r_factor());
            self.matrix(q_full.as_ref());
            self.matrix(q_slice.as_ref());
            self.matrix(q_rhs.as_ref());
            self.matrix(qt_rhs.as_ref());
        }

        // 2. Packed lower Cholesky + triangular solves across tail and blocked sizes.
        for n in [1_usize, 2, 17, 64] {
            let a = gen_spd(n, 1100 + n as u64);
            let b = gen_col(n, 1200 + n as u64);
            let mut packed = Vec::with_capacity(packed_lower_len(n)?);
            for i in 0..n {
                for j in 0..=i {
                    packed.push(a[(i, j)]);
                }
            }
            cholesky_packed_lower_in_place(n, &mut packed)?;
            let mut y = b.as_slice().to_vec();
            trsv_packed_lower_in_place(n, &packed, &mut y)?;
            let mut x = y.clone();
            trsv_packed_lower_t_in_place(n, &packed, &mut x)?;

            self.matrix(a.as_ref());
            self.vector(b.as_slice());
            self.vector(&packed);
            self.vector(&y);
            self.vector(&x);
        }

        // 3. Symmetric Toeplitz Levinson & Durbin (well-conditioned + ill-conditioned).
        let well_col: Vec<f64> = (0..32).map(|k| 0.7_f64.powi(k)).collect();
        let ill_col: Vec<f64> = (0..24)
            .map(|k| (-0.08 * (k as f64).powi(2)).exp() + if k == 0 { 1e-7 } else { 0.0 })
            .collect();
        for (idx, first_col) in [&well_col, &ill_col].into_iter().enumerate() {
            let n = first_col.len();
            let rhs = gen_col(n, 1301 + idx as u64);
            let x = solve_symmetric_toeplitz(first_col, rhs.as_slice())?;
            let mut x_into = vec![0.0; n];
            solve_symmetric_toeplitz_into(first_col, rhs.as_slice(), &mut x_into, &mut ws)?;
            let mut y_durbin = vec![0.0; n - 1];
            let mut refl = vec![0.0; n - 1];
            let schur_res =
                durbin_toeplitz_into(first_col, &mut y_durbin, Some(&mut refl), &mut ws)?;

            self.vector(first_col);
            self.vector(rhs.as_slice());
            self.vector(x.as_slice());
            self.vector(&x_into);
            self.vector(&y_durbin);
            self.vector(&refl);
            self.vector(&[schur_res]);
        }

        // 4. LowRankPlusDiag (vector diagonal and negative-alpha scalar diagonal).
        {
            let (k, n) = (8_usize, 36_usize);
            let alpha = 1.75_f64;
            let b = gen_dense(k, n, 1401);
            let d: Vec<f64> = (0..n).map(|i| 1.5 + 0.1 * i as f64).collect();
            let v = gen_col(n, 1402);
            let op = LowRankPlusDiag::with_diag(alpha, b.as_ref(), &d)?;
            let mv = op.matvec(v.as_slice())?;
            let qf = op.quad_form(v.as_slice())?;
            self.vector(&[alpha]);
            self.matrix(b.as_ref());
            self.vector(&d);
            self.vector(v.as_slice());
            self.vector(mv.as_slice());
            self.vector(&[qf]);
        }
        {
            let (k, n) = (6_usize, 24_usize);
            let alpha = -0.5_f64;
            let scalar_d = 12.0_f64;
            let b = gen_dense(k, n, 1403);
            let d = vec![scalar_d; n];
            let v = gen_col(n, 1404);
            let op = LowRankPlusDiag::with_scalar_diag(alpha, b.as_ref(), scalar_d)?;
            let mv = op.matvec(v.as_slice())?;
            let qf = op.quad_form(v.as_slice())?;
            self.vector(&[alpha]);
            self.matrix(b.as_ref());
            self.vector(&d);
            self.vector(v.as_slice());
            self.vector(mv.as_slice());
            self.vector(&[qf]);
        }

        // 5. Blocked lower TRMM (left, t_right, lower; both _into and _in_place).
        {
            let (m, n) = (72_usize, 28_usize);
            let raw1 = gen_dense(m, m, 1451);
            let raw2 = gen_dense(m, m, 1452);
            let l1_clean = Mat::from_fn(m, m, |i, j| match i.cmp(&j) {
                std::cmp::Ordering::Less => 0.0,
                std::cmp::Ordering::Equal => raw1[(i, j)] + 2.0,
                std::cmp::Ordering::Greater => raw1[(i, j)],
            });
            let l2_clean = Mat::from_fn(m, m, |i, j| match i.cmp(&j) {
                std::cmp::Ordering::Less => 0.0,
                std::cmp::Ordering::Equal => raw2[(i, j)] + 2.0,
                std::cmp::Ordering::Greater => raw2[(i, j)],
            });
            // Poison strict upper triangles passed to LinearSpan to confirm they are unread.
            let l1_nan = Mat::from_fn(m, m, |i, j| if i < j { f64::NAN } else { l1_clean[(i, j)] });
            let l2_nan = Mat::from_fn(m, m, |i, j| if i < j { f64::NAN } else { l2_clean[(i, j)] });
            let z_left = gen_dense(m, n, 1453);
            let z_right = gen_dense(n, m, 1454);

            let mut out_left = Mat::zeros(m, n);
            blas::trmm_lower_left_into(
                out_left.as_mut(),
                l1_nan.as_ref(),
                z_left.as_ref(),
                Par::Seq,
                &mut ws,
            )?;
            let mut ip_left = z_left.clone();
            blas::trmm_lower_left_in_place(l1_nan.as_ref(), ip_left.as_mut(), Par::Seq, &mut ws)?;

            let mut out_right = Mat::zeros(n, m);
            blas::trmm_lower_t_right_into(
                out_right.as_mut(),
                z_right.as_ref(),
                l1_nan.as_ref(),
                Par::Seq,
                &mut ws,
            )?;
            let mut ip_right = z_right.clone();
            blas::trmm_lower_t_right_in_place(
                l1_nan.as_ref(),
                ip_right.as_mut(),
                Par::Seq,
                &mut ws,
            )?;

            let mut out_ll = Mat::zeros(m, m);
            blas::trmm_lower_lower_into(
                out_ll.as_mut(),
                l1_nan.as_ref(),
                l2_nan.as_ref(),
                Par::Seq,
                &mut ws,
            )?;
            let mut ip_ll = l2_nan.clone();
            blas::trmm_lower_lower_in_place(l1_nan.as_ref(), ip_ll.as_mut(), Par::Seq, &mut ws)?;

            self.matrix(l1_clean.as_ref());
            self.matrix(l2_clean.as_ref());
            self.matrix(z_left.as_ref());
            self.matrix(z_right.as_ref());
            self.matrix(out_left.as_ref());
            self.matrix(ip_left.as_ref());
            self.matrix(out_right.as_ref());
            self.matrix(ip_right.as_ref());
            self.matrix(out_ll.as_ref());
            self.matrix(ip_ll.as_ref());
        }

        // 6. Cholesky::row_quad_form_inv_into across multiple row panels.
        {
            let (m, n) = (200_usize, 32_usize);
            let m_spd = gen_spd(n, 1501);
            let x = gen_dense(m, n, 1502);
            let chol = Cholesky::factor(m_spd.as_ref())?;
            let mut diag = vec![0.0; m];
            chol.row_quad_form_inv_into(x.as_ref(), &mut diag, &mut ws)?;
            self.matrix(m_spd.as_ref());
            self.matrix(x.as_ref());
            self.vector(&diag);
        }

        // 7. Matrix-free solve_spd_cg_op[_unpreconditioned]_into on 2D grid Laplacian.
        {
            let n = 100_usize;
            let (grid, _) = build_grid_laplacian_2d(10, 0.05)?;
            let dense = grid.to_dense_row_major()?;
            let inv_diag: Vec<f64> = (0..n).map(|i| 1.0 / dense[i * n + i]).collect();
            let rhs = gen_col(n, 1601);
            let mut x_pre = vec![0.0; n];
            let _ = solve_spd_cg_op_into(
                n,
                |v, out| spmv_csc_into(grid.as_view(), v, out),
                |r, z| {
                    for ((zi, &ri), &id) in z.iter_mut().zip(r.iter()).zip(inv_diag.iter()) {
                        *zi = ri * id;
                    }
                    Ok(())
                },
                rhs.as_slice(),
                &mut x_pre,
                1e-12,
                2000,
                &mut ws,
            )?;
            let mut x_unpre = vec![0.0; n];
            let _ = solve_spd_cg_op_unpreconditioned_into(
                n,
                |v, out| spmv_csc_into(grid.as_view(), v, out),
                rhs.as_slice(),
                &mut x_unpre,
                1e-12,
                2000,
                &mut ws,
            )?;
            self.vector(&dense);
            self.vector(rhs.as_slice());
            self.vector(&x_pre);
            self.vector(&x_unpre);
        }

        // 8. SymEig::nearest_psd_with_rel_floor (indefinite, relative-clipped SPD, fast-path SPD).
        {
            let indef = gen_symmetric(32, 1701);
            let spd = gen_spd(32, 1702);
            for (a, abs_floor, rel_floor) in [
                (&indef, 1e-6_f64, 1e-3_f64),
                (&spd, 1e-6_f64, 0.25_f64),
                (&spd, 1e-6_f64, 0.0_f64),
            ] {
                let proj = SymEig::nearest_psd_with_rel_floor(a.as_ref(), abs_floor, rel_floor)?;
                self.matrix(a.as_ref());
                self.vector(&[abs_floor, rel_floor]);
                self.matrix(proj.as_ref());
            }
        }

        // 9. WeightedMgsBasis::build_full_rank (moderate and wide power-of-two weights).
        {
            let (m, k) = (48_usize, 12_usize);
            let w_mod: Vec<f64> = (0..m).map(|i| 0.1 + (i % 7) as f64 * 0.5).collect();
            let w_pow2: Vec<f64> = (0..m)
                .map(|i| 2.0_f64.powi(-12 + 2 * (i % 13) as i32))
                .collect();
            for (idx, w) in [&w_mod, &w_pow2].into_iter().enumerate() {
                let x = gen_dense(m, k, 1751 + idx as u64 * 2);
                let y = gen_col(m, 1752 + idx as u64 * 2);
                let basis = WeightedMgsBasis::build_full_rank(x.as_ref(), Some(w), 1e-12)?;
                let resid = basis.project_residual(y.as_slice())?;
                self.matrix(x.as_ref());
                self.vector(w);
                self.vector(y.as_slice());
                self.matrix(basis.basis());
                self.vector(resid.as_slice());
            }
        }

        // 10. ColPivQr OLS inference helpers (full-rank and rank-deficient designs).
        {
            let (m, p, nc) = (48_usize, 12_usize, 4_usize);
            let x = gen_dense(m, p, 1801);
            let left = gen_col(p, 1802);
            let right = gen_col(p, 1803);
            let contrasts = gen_dense(p, nc, 1804);
            let qr = ColPivQr::factor_equilibrated(x.as_ref())?;
            let xtx_pinv = qr.xtx_pinv()?;
            let hat = qr.hat_diag()?;
            let bilin = qr.solve_xtx_inv_bilinear(left.as_slice(), right.as_slice())?;
            let contrast = qr.solve_x_xtx_inv_contrast(left.as_slice())?;
            let mut contrasts_out = Mat::zeros(m, nc);
            qr.solve_x_xtx_inv_contrasts(contrasts.as_ref(), contrasts_out.as_mut())?;

            self.matrix(x.as_ref());
            self.vector(left.as_slice());
            self.vector(right.as_slice());
            self.matrix(contrasts.as_ref());
            self.matrix(xtx_pinv.as_ref());
            self.vector(&hat);
            self.vector(&[bilin]);
            self.vector(&contrast);
            self.matrix(contrasts_out.as_ref());
        }
        {
            let (m, p) = (40_usize, 10_usize);
            let mut x_rd = gen_dense(m, p, 1810);
            for i in 0..m {
                x_rd[(i, 8)] = 2.0 * x_rd[(i, 0)] - x_rd[(i, 1)];
                x_rd[(i, 9)] = x_rd[(i, 2)] + 0.5 * x_rd[(i, 3)];
            }
            let qr_rd = ColPivQr::factor_equilibrated(x_rd.as_ref())?;
            let xtx_pinv_rd = qr_rd.xtx_pinv()?;
            let hat_rd = qr_rd.hat_diag()?;
            self.matrix(x_rd.as_ref());
            self.matrix(xtx_pinv_rd.as_ref());
            self.vector(&hat_rd);
        }

        Ok(())
    }

    fn v014_exact(&mut self) -> Result<(), String> {
        let mut ws = Workspace::new();

        // 11. Compensated dot and compensated GEMV / GEMV_T under catastrophic cancellation.
        let a1 = [
            2.0_f64.powi(60),
            1.25,
            -2.0_f64.powi(60),
            2.0_f64.powi(58),
            -2.0_f64.powi(58),
            0.375,
            2.0_f64.powi(-10),
            -2.0_f64.powi(-12),
        ];
        let b1 = [1.0, 1.5, 1.0, 1.25, 1.25, -2.0, 1.0, 2.0];
        let dot1 =
            blas::compensated_dot(&a1, &b1).map_err(|e| format!("compensated_dot 1: {e}"))?;

        let a2 = [
            2.0_f64.powi(80),
            1.0,
            -2.0_f64.powi(80),
            2.0_f64.powi(40),
            0.25,
            -2.0_f64.powi(40),
        ];
        let b2 = [1.0, 3.0, 1.0, 1.0, 4.0, 1.0];
        let dot2 =
            blas::compensated_dot(&a2, &b2).map_err(|e| format!("compensated_dot 2: {e}"))?;

        self.vector(&a1);
        self.vector(&b1);
        self.vector(&[dot1]);
        self.vector(&a2);
        self.vector(&b2);
        self.vector(&[dot2]);

        let alpha = 1.0_f64;
        let beta = -1.0_f64;
        let rows = [
            [
                2.0_f64.powi(60),
                1.0,
                -2.0_f64.powi(60),
                2.0_f64.powi(40),
                0.5,
                -2.0_f64.powi(40),
            ],
            [2.0_f64.powi(80), 0.0, 0.0, 0.0, 2.5, 0.0],
            [
                2.0_f64.powi(55),
                -2.0_f64.powi(55),
                2.0_f64.powi(-20),
                1.0,
                -1.0,
                3.25,
            ],
            [-2.0_f64.powi(70), 2.0_f64.powi(70), 0.125, -0.25, 0.5, 1.0],
        ];
        let a = Mat::from_fn(4, 6, |i, j| rows[i][j]);
        let a_t = Mat::from_fn(6, 4, |i, j| rows[j][i]);
        let x = [1.0_f64; 6];
        let y_init = [0.25, 2.0_f64.powi(80), 0.0, 0.375];
        let mut y_gemv = y_init;
        blas::compensated_gemv_into(beta, &mut y_gemv, alpha, a.as_ref(), &x)
            .map_err(|e| format!("compensated_gemv_into: {e}"))?;
        let mut y_gemv_t = y_init;
        blas::compensated_gemv_t_into(beta, &mut y_gemv_t, alpha, a_t.as_ref(), &x)
            .map_err(|e| format!("compensated_gemv_t_into: {e}"))?;

        self.vector(&[alpha, beta]);
        self.matrix(a.as_ref());
        self.vector(&x);
        self.vector(&y_init);
        self.vector(&y_gemv);
        self.matrix(a_t.as_ref());
        self.vector(&y_gemv_t);

        // 12. Cholesky & EquilibratedCholesky iterative refinement on exact-integer H_10.
        let n = 10_usize;
        let scale = 232_792_560.0_f64; // lcm(1..=19), exact binary64 integers
        let a_hilb = Mat::from_fn(n, n, |i, j| scale / ((i + j + 1) as f64));
        let x_true = [1.0, -2.0, 3.0, -1.0, 2.0, -3.0, 1.0, 0.5, -0.5, 1.0];
        let b_hilb = Col::from_fn(n, |i| {
            (0..n).map(|j| a_hilb[(i, j)] * x_true[j]).sum::<f64>()
        });

        let chol = Cholesky::factor(a_hilb.as_ref()).map_err(|e| format!("H10 Cholesky: {e}"))?;
        let x_unref = chol
            .solve(b_hilb.as_ref())
            .map_err(|e| format!("H10 solve: {e}"))?;
        let mut x_ref = Col::zeros(n);
        chol.solve_refined_into(a_hilb.as_ref(), b_hilb.as_ref(), x_ref.as_mut(), &mut ws)
            .map_err(|e| format!("H10 solve_refined_into: {e}"))?;

        let exps = [-20_i32, -16, -12, -8, -4, 0, 4, 8, 12, 16];
        let a_eq = Mat::from_fn(n, n, |i, j| {
            a_hilb[(i, j)] * 2.0_f64.powi(exps[i] + exps[j])
        });
        let b_eq = Col::from_fn(n, |i| b_hilb[i] * 2.0_f64.powi(exps[i]));
        let eq_chol = EquilibratedCholesky::factor(a_eq.as_ref())
            .map_err(|e| format!("graded H10 EquilibratedCholesky: {e}"))?;
        let x_eq_unref = eq_chol
            .solve(b_eq.as_ref())
            .map_err(|e| format!("graded H10 solve: {e}"))?;
        let mut x_eq_ref = Col::zeros(n);
        eq_chol
            .solve_refined_into(a_eq.as_ref(), b_eq.as_ref(), x_eq_ref.as_mut(), &mut ws)
            .map_err(|e| format!("graded H10 solve_refined_into: {e}"))?;

        self.matrix(a_hilb.as_ref());
        self.vector(b_hilb.as_slice());
        self.vector(x_unref.as_slice());
        self.vector(x_ref.as_slice());
        self.matrix(a_eq.as_ref());
        self.vector(b_eq.as_slice());
        self.vector(x_eq_unref.as_slice());
        self.vector(x_eq_ref.as_slice());

        Ok(())
    }

    fn wave3_exact(&mut self) -> Result<(), String> {
        // Compensated symmetric-lower SYMV vs exact Fraction arithmetic across col/row layouts
        // with poisoned strict-upper NaN isolation.
        let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x6789);
        let sym_full = Mat::from_row_major_slice(
            &[
                2.0, -1e20, 0.5, -0.5, //
                -1e20, 0.25, 1e20, 1.0, //
                0.5, 1e20, 3.0, -2.0, //
                -0.5, 1.0, -2.0, 5.0, //
            ],
            4,
            4,
        )
        .map_err(|e| format!("sym_full: {e}"))?;
        let mut sym_poison_cm = sym_full.clone();
        for j in 0..4 {
            for i in 0..j {
                sym_poison_cm[(i, j)] = sentinel;
            }
        }
        let sym_poison_rm = sym_poison_cm.to_row_major();
        let x_sym = [1.0, 1.0, 1.0, 1.0];
        let y_sym_init = [-1e20, 10.0, 1e20, 3.5];
        let (alpha_s, beta_s) = (1.5_f64, -1.5_f64);
        let mut y_sym_cm = y_sym_init;
        let mut y_sym_rm = y_sym_init;
        blas::compensated_symv_lower_into(
            beta_s,
            &mut y_sym_cm,
            alpha_s,
            sym_poison_cm.as_ref(),
            &x_sym,
        )
        .map_err(|e| format!("compensated_symv_lower_into cm: {e}"))?;
        blas::compensated_symv_lower_into(
            beta_s,
            &mut y_sym_rm,
            alpha_s,
            sym_poison_rm.as_ref(),
            &x_sym,
        )
        .map_err(|e| format!("compensated_symv_lower_into rm: {e}"))?;

        self.vector(&[alpha_s, beta_s]);
        self.matrix(sym_full.as_ref());
        self.vector(&x_sym);
        self.vector(&y_sym_init);
        self.vector(&y_sym_cm);
        self.vector(&y_sym_rm);

        Ok(())
    }

    fn extended_scipy(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let mut ws = Workspace::new();

        // 1. EquilibratedLu on a strongly row/col graded invertible matrix.
        {
            let n = 20_usize;
            let raw = gen_invertible(n, 1901);
            let rs: Vec<f64> = (0..n)
                .map(|i| 2.0_f64.powi(((i % 10) as i32 - 5) * 10))
                .collect();
            let cs: Vec<f64> = (0..n)
                .map(|j| 2.0_f64.powi(((j % 10) as i32 - 5) * 10))
                .collect();
            let a = Mat::from_fn(n, n, |i, j| raw[(i, j)] * rs[i] * cs[j]);
            let x_unit = gen_col(n, 1902);
            let raw_b = blas::gemv(raw.as_ref(), x_unit.as_slice())?;
            let b = Col::from_fn(n, |i| raw_b[i] * rs[i]);
            let lu = EquilibratedLu::factor(a.as_ref())?;
            let x = lu.solve(b.as_ref())?;
            let inv = lu.inverse()?;
            let (sgn, ld) = lu.log_abs_det();
            self.matrix(a.as_ref());
            self.vector(&rs);
            self.vector(&cs);
            self.vector(x_unit.as_slice());
            self.vector(b.as_slice());
            self.vector(x.as_slice());
            self.matrix(inv.as_ref());
            self.vector(&[sgn, ld]);
        }

        // 2. GivensQrState streaming & merge least squares.
        {
            let (m, p) = (40_usize, 8_usize);
            let x = gen_dense(m, p, 1911);
            let y = gen_col(m, 1912);
            let mut s1 = GivensQrState::new(p)?;
            let mut s2 = GivensQrState::new(p)?;
            let mut row = vec![0.0; p];
            for i in 0..m / 2 {
                for j in 0..p {
                    row[j] = x[(i, j)];
                }
                s1.push_row(&row, y[i])?;
            }
            for i in m / 2..m {
                for j in 0..p {
                    row[j] = x[(i, j)];
                }
                s2.push_row(&row, y[i])?;
            }
            s1.merge_in_place(&s2)?;
            let beta = s1.solve_ls(1e-12)?;
            self.matrix(x.as_ref());
            self.vector(y.as_slice());
            self.vector(beta.as_slice());
        }

        // 3. SymEig::{inv_sqrt_psd, psd_pinv_with_rank} on rank-deficient PSD.
        {
            let n = 16_usize;
            let raw = gen_dense(n, 12, 1921);
            let psd = blas::gemm(raw.as_ref(), raw.as_ref().transpose(), Par::Seq)?;
            let eig = SymEig::factor(psd.as_ref())?;
            let inv_sqrt = eig.inv_sqrt_psd(Some(1e-10))?;
            let (pinv, rank) = eig.psd_pinv_with_rank(Some(1e-10))?;
            self.matrix(psd.as_ref());
            self.matrix(inv_sqrt.as_ref());
            self.matrix(pinv.as_ref());
            self.vector(&[rank as f64]);
        }

        // 4. BandedCholesky::solve_refined_into on stiff HP filter (lambda=14400).
        {
            let n = 80_usize;
            let (d0, d1, d2) = build_hp_filter_bands(n, 14_400.0);
            let bands: [&[f64]; 3] = [&d0, &d1, &d2];
            let rhs = gen_col(n, 1931);
            let chol = BandedCholesky::factor(&bands)?;
            let mut x_ref = vec![0.0; n];
            chol.solve_refined_into(&bands, rhs.as_slice(), &mut x_ref, &mut ws)?;
            self.vector(&d0);
            self.vector(&d1);
            self.vector(&d2);
            self.vector(rhs.as_slice());
            self.vector(&x_ref);
            self.vector(&[chol.log_det()]);
        }

        // 5. 3-phase SparseCholesky, blocked multi-RHS solve_mat_into, and Takahashi SelInv
        //    on a composite 36x36 graph (5x5 2D grid + 8-node arrowhead + 3-node disconnected block).
        {
            let n = 36_usize;
            let build_composite =
                |diag_shift: f64, edge_scale: f64| -> Result<CscMat, linearspan::Error> {
                    let mut t = Vec::new();
                    // Component 1: 5x5 2D grid (0..25)
                    for y in 0..5_usize {
                        for x in 0..5_usize {
                            let u = y * 5 + x;
                            t.push((u, u, 4.3 + diag_shift + 0.02 * (u as f64)));
                            if x + 1 < 5 {
                                t.push((u + 1, u, -0.95 * edge_scale));
                                t.push((u, u + 1, -0.95 * edge_scale));
                            }
                            if y + 1 < 5 {
                                t.push((u + 5, u, -0.9 * edge_scale));
                                t.push((u, u + 5, -0.9 * edge_scale));
                            }
                        }
                    }
                    // Component 2: 8-node arrowhead (hub at 25, leaves 26..33)
                    t.push((25, 25, 12.0 + diag_shift));
                    for leaf in 26..33_usize {
                        let w = -0.45 * edge_scale * (1.0 + 0.05 * ((leaf - 26) as f64));
                        t.push((leaf, leaf, 3.2 + diag_shift + 0.03 * (leaf as f64)));
                        t.push((leaf, 25, w));
                        t.push((25, leaf, w));
                    }
                    // Component 3: Disconnected 3x3 dense SPD block (33..36)
                    for j in 33..36_usize {
                        t.push((j, j, 5.0 + diag_shift));
                        for i in (j + 1)..36_usize {
                            t.push((i, j, 0.6 * edge_scale));
                            t.push((j, i, 0.6 * edge_scale));
                        }
                    }
                    CscMat::from_triplets(n, n, &t)
                };

            let a_init = build_composite(0.0, 1.0)?;
            let a_refac = build_composite(0.25, 0.92)?;
            let sym = SymbolicSparseCholesky::analyze(a_init.as_view())?;
            let mut chol = SparseCholesky::factor_with_symbolic(&sym, a_init.as_view(), &mut ws)?;
            chol.refactor_into(a_refac.as_view(), &mut ws)?;

            let k_rhs = 11_usize;
            let rhs = gen_dense(n, k_rhs, 1941);
            let sol_mat = chol.solve_mat(rhs.as_ref())?;
            let mut sol_mat_in = Mat::zeros(n, k_rhs);
            chol.solve_mat_into(rhs.as_ref(), sol_mat_in.as_mut(), &mut ws)?;

            let mut sel = chol.selected_inverse()?;
            chol.selected_inverse_into(&mut sel, &mut ws)?;
            let inv_diag = chol.inverse_diag()?;

            let mut b_triplets = Vec::new();
            let mut mask = Mat::zeros(n, n);
            for col in 0..n {
                if let Some((rows, _)) = sel.col_entries(col) {
                    for &row in rows {
                        mask[(row, col)] = 1.0;
                        if row >= col {
                            let val = ((row * 7 + col * 13 + 5) as f64 * 0.29).sin();
                            b_triplets.push((row, col, val));
                            if row != col {
                                b_triplets.push((col, row, val));
                            }
                        }
                    }
                }
            }
            let b_csc = CscMat::from_triplets(n, n, &b_triplets)?;
            let tr_ab = sparse_spd_trace_ainv_b_with_workspace(&chol, b_csc.as_view(), &mut ws)?;

            let a_dense_vec = a_refac.to_dense_row_major()?;
            let a_dense = Mat::from_fn(n, n, |i, j| a_dense_vec[i * n + j]);
            let sel_csc = sel.into_csc()?;
            let sel_dense_vec = sel_csc.to_dense_row_major()?;
            let sel_dense = Mat::from_fn(n, n, |i, j| sel_dense_vec[i * n + j]);
            let b_dense_vec = b_csc.to_dense_row_major()?;
            let b_dense = Mat::from_fn(n, n, |i, j| b_dense_vec[i * n + j]);

            self.matrix(a_dense.as_ref());
            self.matrix(rhs.as_ref());
            self.matrix(sol_mat.as_ref());
            self.matrix(sol_mat_in.as_ref());
            self.matrix(sel_dense.as_ref());
            self.matrix(mask.as_ref());
            self.vector(&inv_diag);
            self.matrix(b_dense.as_ref());
            self.vector(&[chol.log_det(), tr_ab]);
        }

        // 6. Fixed-tree TSQR UnpivotedQr (m = 2100 >> n = 20, full-rank & rank-deficient) with
        //    0-ULP 1T == 2T == 4T determinism check.
        for (idx, rank_def) in [false, true].into_iter().enumerate() {
            let (m, n) = (2_100_usize, 20_usize);
            let mut a = gen_dense(m, n, 1951 + idx as u64);
            if rank_def {
                for i in 0..m {
                    a[(i, 7)] = 0.0;
                    a[(i, 18)] = 1.5 * a[(i, 2)] - 0.5 * a[(i, 5)];
                }
            }
            let rhs = gen_dense(m, 4, 1961 + idx as u64);
            let qr_seq = UnpivotedQr::factor_with_par(a.as_ref(), Par::Seq)?;
            let qr_2t = UnpivotedQr::factor_with_par(a.as_ref(), Par::Threads(2))?;
            let qr_4t = UnpivotedQr::factor_with_par(a.as_ref(), Par::Threads(4))?;
            if !crate::oracles::check_bitwise_eq_mat(qr_seq.r_factor(), qr_2t.r_factor())
                || !crate::oracles::check_bitwise_eq_mat(qr_seq.r_factor(), qr_4t.r_factor())
            {
                return Err("TSQR UnpivotedQr R changed across thread budgets".into());
            }
            let q_thin = qr_seq.q_cols(0..n)?;
            let q_thin_4t = qr_4t.q_cols(0..n)?;
            if !crate::oracles::check_bitwise_eq_mat(q_thin.as_ref(), q_thin_4t.as_ref()) {
                return Err("TSQR UnpivotedQr q_cols changed across thread budgets".into());
            }
            let q_null = qr_seq.q_cols(n..n + 6)?;
            let mut q_rhs = rhs.clone();
            qr_seq.apply_q_left_in_place(q_rhs.as_mut(), &mut ws)?;
            let mut qt_a = a.clone();
            qr_seq.apply_q_transpose_left_in_place(qt_a.as_mut(), &mut ws)?;
            let mut roundtrip = rhs.clone();
            qr_seq.apply_q_left_in_place(roundtrip.as_mut(), &mut ws)?;
            qr_seq.apply_q_transpose_left_in_place(roundtrip.as_mut(), &mut ws)?;

            self.matrix(a.as_ref());
            self.matrix(rhs.as_ref());
            self.matrix(qr_seq.r_factor());
            self.matrix(q_thin.as_ref());
            self.matrix(q_null.as_ref());
            self.matrix(qt_a.as_ref().subrows(0, n)?);
            self.matrix(roundtrip.as_ref());
        }

        // 7. Blocked *tpqrt triangular QR merge & panel update (multi-block n = 40 > TPQRT_NB = 32).
        {
            let (m_chunk, n) = (56_usize, 40_usize);
            let a_full = gen_dense(3 * m_chunk, n, 1971);
            let c0 = a_full.as_ref().subrows(0, m_chunk)?;
            let c1 = a_full.as_ref().subrows(m_chunk, m_chunk)?;
            let c2 = a_full.as_ref().subrows(2 * m_chunk, m_chunk)?;

            let r0 = UnpivotedQr::factor(c0)?.r_factor().to_owned_mat();
            let r1 = UnpivotedQr::factor(c1)?.r_factor().to_owned_mat();
            let r2 = UnpivotedQr::factor(c2)?.r_factor().to_owned_mat();

            let mut r01 = Mat::zeros(n, n);
            merge_triangular_qr_into(r0.as_ref(), r1.as_ref(), r01.as_mut(), &mut ws)?;
            let mut r_tree = Mat::zeros(n, n);
            merge_triangular_qr_into(r01.as_ref(), r2.as_ref(), r_tree.as_mut(), &mut ws)?;

            let mut r_stream = r0.clone();
            update_triangular_qr_panel_in_place(r_stream.as_mut(), c1, &mut ws)?;
            update_triangular_qr_panel_in_place(r_stream.as_mut(), c2, &mut ws)?;

            self.matrix(a_full.as_ref());
            self.matrix(r_tree.as_ref());
            self.matrix(r_stream.as_ref());
        }

        // 8. ColPivQr compact-WY Q actions across tall full-rank, rank-deficient, wide, and equilibrated.
        for (idx, (m, p, rank_def, wide_eq)) in [
            (56_usize, 20_usize, false, false),
            (48, 16, true, false),
            (18, 30, false, false),
            (52, 14, false, true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut a = gen_dense(m, p, 1981 + idx as u64);
            if rank_def {
                for i in 0..m {
                    a[(i, 12)] = 2.0 * a[(i, 0)] - a[(i, 1)];
                    a[(i, 13)] = 0.0;
                    a[(i, 14)] = -0.5 * a[(i, 3)] + a[(i, 4)];
                }
            } else if wide_eq {
                for j in 0..p {
                    let scale = 2.0_f64.powi((j as i32 - 7) * 18);
                    for i in 0..m {
                        a[(i, j)] *= scale;
                    }
                }
            }
            let rhs = gen_dense(m, 5, 1991 + idx as u64);
            let qr = if wide_eq {
                ColPivQr::factor_equilibrated(a.as_ref())?
            } else {
                ColPivQr::factor(a.as_ref())?
            };
            let q_full = qr.q_cols(0..m)?;
            let mut q_rhs = Mat::zeros(m, 5);
            qr.apply_q_left_into(rhs.as_ref(), q_rhs.as_mut(), &mut ws)?;
            let mut qt_rhs = Mat::zeros(m, 5);
            qr.apply_q_transpose_left_into(rhs.as_ref(), qt_rhs.as_mut(), &mut ws)?;

            let perm_f64: Vec<f64> = qr.pivot_order().iter().map(|&c| c as f64).collect();
            let scales_f64: Vec<f64> = qr
                .col_scale_exponents()
                .iter()
                .map(|&e| 2.0_f64.powi(e))
                .collect();

            self.matrix(a.as_ref());
            self.matrix(rhs.as_ref());
            self.vector(&perm_f64);
            self.vector(&scales_f64);
            self.matrix(qr.r_factor());
            self.matrix(q_full.as_ref());
            self.matrix(q_rhs.as_ref());
            self.matrix(qt_rhs.as_ref());
        }

        // 9. Blocked triangular-output GEMMT (lower & upper, Workspace & WorkspaceFrame, 1T == 2T == 4T)
        //    with strict unread-triangle NaN sentinel isolation across non-power-of-two blocks.
        {
            let (n, k) = (75_usize, 53_usize);
            let a = gen_dense(n, k, 2001);
            let b = gen_dense(k, n, 2002);
            let c0 = gen_dense(n, n, 2003);
            let (alpha, beta) = (1.25_f64, -0.5_f64);
            let sentinel = f64::from_bits(f64::NAN.to_bits() | 0x3333);

            let mut c_lo = c0.clone();
            let mut c_up = c0.to_row_major();
            for j in 0..n {
                for i in 0..j {
                    c_lo[(i, j)] = sentinel;
                }
                for i in (j + 1)..n {
                    c_up[(i, j)] = sentinel;
                }
            }
            let mut c_lo_fr = c_lo.clone();
            let mut c_up_fr = c_up.clone();

            blas::gemmt_lower_into(
                beta,
                c_lo.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )?;
            blas::gemmt_upper_into(
                beta,
                c_up.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Seq,
                &mut ws,
            )?;

            let fbytes = blas::gemmt_workspace_bytes(n, k, Par::Threads(4))?;
            let mut fws = Workspace::with_capacity_bytes(fbytes)?;
            blas::gemmt_lower_into_with_frame(
                beta,
                c_lo_fr.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                fws.scope(),
            )?;
            blas::gemmt_upper_into_with_frame(
                beta,
                c_up_fr.as_mut(),
                alpha,
                a.as_ref(),
                b.as_ref(),
                Par::Threads(4),
                fws.scope(),
            )?;

            for j in 0..n {
                for i in 0..n {
                    if i >= j {
                        if c_lo[(i, j)].to_bits() != c_lo_fr[(i, j)].to_bits() {
                            return Err("gemmt_lower 1T vs 4T bitwise mismatch".into());
                        }
                    } else if c_lo[(i, j)].to_bits() != sentinel.to_bits()
                        || c_lo_fr[(i, j)].to_bits() != sentinel.to_bits()
                    {
                        return Err("gemmt_lower touched strict upper triangle".into());
                    } else {
                        c_lo[(i, j)] = 0.0;
                    }

                    if i <= j {
                        if c_up[(i, j)].to_bits() != c_up_fr[(i, j)].to_bits() {
                            return Err("gemmt_upper 1T vs 4T bitwise mismatch".into());
                        }
                    } else if c_up[(i, j)].to_bits() != sentinel.to_bits()
                        || c_up_fr[(i, j)].to_bits() != sentinel.to_bits()
                    {
                        return Err("gemmt_upper touched strict lower triangle".into());
                    } else {
                        c_up[(i, j)] = 0.0;
                    }
                }
            }

            self.vector(&[alpha, beta]);
            self.matrix(a.as_ref());
            self.matrix(b.as_ref());
            self.matrix(c0.as_ref());
            self.matrix(c_lo.as_ref());
            self.matrix(c_up.as_ref());
        }

        // 10. Values-only SymEig (1-stage N=64, 2-stage SBR N=520 with 1T==4T bitwise check,
        //     and extreme dyadic scales 2^-900 / 2^900) vs scipy.linalg.eigvalsh.
        for &(n, seed) in &[(64_usize, 2011_u64), (520, 2012)] {
            let a = gen_symmetric(n, seed);
            let ev_seq = SymEig::eigenvalues_only_with_par(a.as_ref(), Par::Seq)?;
            let mut ev_par = vec![0.0_f64; n];
            let mut ev_ws = Workspace::with_capacity_bytes(
                SymEig::eigenvalues_only_workspace_bytes(n, Par::Threads(4))?,
            )?;
            SymEig::eigenvalues_only_into_with_par(
                a.as_ref(),
                &mut ev_par,
                Par::Threads(4),
                &mut ev_ws,
            )?;
            if !crate::oracles::check_bitwise_eq_slice(&ev_seq, &ev_par) {
                return Err(format!("SymEig::eigenvalues_only N={n} 1T vs 4T mismatch").into());
            }
            self.matrix(a.as_ref());
            self.vector(&ev_seq);
        }
        {
            let a_base = gen_symmetric(24, 2013);
            let a_lo = Mat::from_fn(24, 24, |i, j| a_base[(i, j)] * 2.0_f64.powi(-900));
            let a_hi = Mat::from_fn(24, 24, |i, j| a_base[(i, j)] * 2.0_f64.powi(900));
            let ev_lo = SymEig::eigenvalues_only(a_lo.as_ref())?;
            let ev_hi = SymEig::eigenvalues_only(a_hi.as_ref())?;
            self.matrix(a_base.as_ref());
            self.vector(&ev_lo);
            self.vector(&ev_hi);
        }

        // 11. Values-only ThinSvd (1-stage 64x48, 2-stage SBR 260x260, tall QR+SBR 420x260
        //     with 1T==4T bitwise checks, and extreme scales 2^-900 / 2^900) vs scipy.linalg.svd.
        for &(m, n, seed) in &[
            (64_usize, 48_usize, 2021_u64),
            (260, 260, 2022),
            (420, 260, 2023),
        ] {
            let a = gen_dense(m, n, seed);
            let sv_seq = ThinSvd::singular_values_only_with_par(a.as_ref(), Par::Seq)?;
            let mut sv_par = vec![0.0_f64; m.min(n)];
            let mut sv_ws = Workspace::with_capacity_bytes(
                ThinSvd::singular_values_only_workspace_bytes(m, n, Par::Threads(4))?,
            )?;
            ThinSvd::singular_values_only_into_with_par(
                a.as_ref(),
                &mut sv_par,
                Par::Threads(4),
                &mut sv_ws,
            )?;
            if !crate::oracles::check_bitwise_eq_slice(&sv_seq, &sv_par) {
                return Err(
                    format!("ThinSvd::singular_values_only {m}x{n} 1T vs 4T mismatch").into(),
                );
            }
            self.matrix(a.as_ref());
            self.vector(&sv_seq);
        }
        {
            let a_base = gen_dense(24, 20, 2024);
            let a_lo = Mat::from_fn(24, 20, |i, j| a_base[(i, j)] * 2.0_f64.powi(-900));
            let a_hi = Mat::from_fn(24, 20, |i, j| a_base[(i, j)] * 2.0_f64.powi(900));
            let sv_lo = ThinSvd::singular_values_only(a_lo.as_ref())?;
            let sv_hi = ThinSvd::singular_values_only(a_hi.as_ref())?;
            self.matrix(a_base.as_ref());
            self.vector(&sv_lo);
            self.vector(&sv_hi);
        }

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
    fixtures
        .v014_scipy()
        .map_err(|e| format!("v0.1.4 scipy fixtures: {e}"))?;
    fixtures
        .extended_scipy()
        .map_err(|e| format!("extended scipy fixtures: {e}"))?;

    crate::nist::append_nist(&mut fixtures)?;
    fixtures.analytic()?;
    fixtures.v014_exact()?;
    fixtures.wave3_exact()?;

    let mut cmd = if std::path::Path::new("crates/linearspan-bench/.venv/bin/python3").is_file() {
        Command::new("crates/linearspan-bench/.venv/bin/python3")
    } else if std::path::Path::new("crates/linearspan-bench/.venv/Scripts/python.exe").is_file() {
        Command::new("crates/linearspan-bench/.venv/Scripts/python.exe")
    } else if std::path::Path::new(".venv/bin/python3").is_file() {
        Command::new(".venv/bin/python3")
    } else {
        Command::new("python3")
    };
    let mut child = cmd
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
