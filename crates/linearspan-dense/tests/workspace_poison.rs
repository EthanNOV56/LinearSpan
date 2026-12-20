//! `[0x00, 0x3F, 0xFF]` byte-pattern `Workspace` poisoning (`codeberg_326`) across dense
//! `*_into` and `*_in_place` entry points, plus padded `MatMut` sentinel preservation
//! (`codeberg_305`).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    reason = "integration test fixtures have statically valid shapes and finite inputs"
)]

use linearspan_blas as _;
use linearspan_core::{Col, Mat, MatMut, MatRef, Par, Workspace};
use linearspan_dense::{
    Cholesky, ColPivQr, ColPivQrBuffer, EquilibratedCholesky, Lu, SmallQr, UnpivotedQr,
    UnpivotedQrBuffer, durbin_toeplitz_into, solve_discrete_lyapunov_into,
    solve_symmetric_toeplitz_into,
};

const POISON_BYTES: [u8; 3] = [0x00, 0x3F, 0xFF];
const SENTINEL_BITS: u64 = 0x7ff8_1234_5678_9abc;

#[derive(Clone, Copy, Debug)]
enum Order {
    C,
    F,
}

const ORDERS: [Order; 2] = [Order::C, Order::F];

/// Fill every byte of a pre-warmed `Workspace` with `byte` via safe `f64` bit patterns,
/// then reset the workspace so the poisoned capacity is handed out on the next checkout.
fn poison_workspace(ws: &mut Workspace, min_bytes: usize, byte: u8) {
    let target = ws.capacity_bytes().max(min_bytes).max(4096);
    ws.preallocate(target).unwrap();
    let n_f64 = ws.capacity_bytes() / core::mem::size_of::<f64>();
    let pattern = f64::from_bits(u64::from_ne_bytes([byte; 8]));
    {
        let (slice, _) = ws.scope().try_alloc::<f64>(n_f64).unwrap();
        slice.fill(pattern);
    }
    ws.reset();
}

fn assert_mat_bits_eq(got: MatRef<'_, f64>, want: MatRef<'_, f64>, ctx: &str) {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape mismatch");
    for i in 0..got.nrows() {
        for j in 0..got.ncols() {
            assert_eq!(
                got[(i, j)].to_bits(),
                want[(i, j)].to_bits(),
                "{ctx}: bitwise mismatch at ({i}, {j}): got={} want={}",
                got[(i, j)],
                want[(i, j)]
            );
        }
    }
}

fn assert_slice_bits_eq(got: &[f64], want: &[f64], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{ctx}: bitwise mismatch at [{idx}]: got={g} want={w}"
        );
    }
}

fn assert_mat_close(got: MatRef<'_, f64>, want: MatRef<'_, f64>, tol: f64, ctx: &str) {
    assert_eq!(got.shape(), want.shape(), "{ctx}: shape mismatch");
    for i in 0..got.nrows() {
        for j in 0..got.ncols() {
            let g = got[(i, j)];
            let w = want[(i, j)];
            assert!(g.is_finite(), "{ctx}: non-finite at ({i}, {j}): {g:?}");
            let scale = w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol * scale,
                "{ctx}: mismatch at ({i}, {j}): got={g:e} want={w:e}"
            );
        }
    }
}

struct PaddedMat {
    data: Vec<f64>,
    offset: usize,
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
}

impl PaddedMat {
    fn new(nrows: usize, ncols: usize, order: Order, active_fill: f64) -> Self {
        let sentinel = f64::from_bits(SENTINEL_BITS);
        let pad = 3;
        let guard = 2;
        let (row_stride, col_stride, body_len) = match order {
            Order::C => {
                let ld = ncols + pad;
                (ld, 1, nrows * ld)
            }
            Order::F => {
                let ld = nrows + pad;
                (1, ld, ncols * ld)
            }
        };
        let mut data = vec![sentinel; body_len + 2 * guard];
        for i in 0..nrows {
            for j in 0..ncols {
                data[guard + i * row_stride + j * col_stride] = active_fill;
            }
        }
        Self {
            data,
            offset: guard,
            nrows,
            ncols,
            row_stride,
            col_stride,
        }
    }

    fn as_ref(&self) -> MatRef<'_, f64> {
        MatRef::from_strided_slice(
            &self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn as_mut(&mut self) -> MatMut<'_, f64> {
        MatMut::from_strided_slice_mut(
            &mut self.data[self.offset..],
            self.nrows,
            self.ncols,
            self.row_stride,
            self.col_stride,
        )
        .unwrap()
    }

    fn assert_sentinels_intact(&self, ctx: &str) {
        let mut active = vec![false; self.data.len()];
        for i in 0..self.nrows {
            for j in 0..self.ncols {
                active[self.offset + i * self.row_stride + j * self.col_stride] = true;
            }
        }
        for (idx, (&val, &is_active)) in self.data.iter().zip(active.iter()).enumerate() {
            if !is_active {
                assert_eq!(
                    val.to_bits(),
                    SENTINEL_BITS,
                    "{ctx}: padding sentinel corrupted at raw index {idx} (got {:#018x})",
                    val.to_bits()
                );
            }
        }
    }
}

fn make_spd(n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        if i == j {
            (n as f64) * 0.5 + 4.0 + (i % 5) as f64 * 0.25
        } else {
            let lo = i.min(j);
            let hi = i.max(j);
            (((lo * 11 + hi * 7 + 3) % 19) as f64 - 9.0) * 0.02
        }
    })
}

fn make_nonsym(n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| {
        let base = (((i * 13 + j * 19 + 5) % 29) as f64 - 14.0) * 0.05;
        if i == j { base + 6.0 } else { base }
    })
}

#[test]
fn workspace_poison_lu_factor_and_solves() {
    for n in [12, 64] {
        let a_cm = make_nonsym(n);
        let a_rm = a_cm.to_row_major();
        let b_col = Col::from_fn(n, |i| ((i * 7 + 3) % 17) as f64 * 0.2 - 1.5);
        let b_mat = Mat::from_fn(n, 5, |i, j| ((i * 5 + j * 11 + 1) % 23) as f64 * 0.15 - 1.2);

        for (layout_tag, a_src) in [("col", &a_cm), ("row", &a_rm)] {
            // Fresh clean baseline.
            let mut clean_ws = Workspace::new();
            let mut clean_lu = a_src.clone();
            let mut clean_perm = vec![0_usize; n];
            let clean_sign =
                Lu::factor_in_place(clean_lu.as_mut(), &mut clean_perm, Par::Seq, &mut clean_ws)
                    .unwrap();
            let mut clean_x_col = Col::zeros(n);
            Lu::solve_with_factor_into(
                clean_lu.as_ref(),
                &clean_perm,
                b_col.as_ref(),
                clean_x_col.as_mut(),
            )
            .unwrap();
            let mut clean_x_mat = Mat::zeros(n, 5);
            Lu::solve_mat_with_factor_into(
                clean_lu.as_ref(),
                &clean_perm,
                b_mat.as_ref(),
                clean_x_mat.as_mut(),
                Par::Seq,
                &mut clean_ws,
            )
            .unwrap();
            let min_cap = clean_ws.capacity_bytes();

            let mut dirty_ws = Workspace::new();
            for &byte in &POISON_BYTES {
                poison_workspace(&mut dirty_ws, min_cap, byte);
                let mut lu_work = a_src.clone();
                let mut perm = vec![usize::MAX; n];
                let sign =
                    Lu::factor_in_place(lu_work.as_mut(), &mut perm, Par::Seq, &mut dirty_ws)
                        .unwrap();
                let ctx = format!("Lu::factor_in_place n={n} {layout_tag} byte={byte:#04x}");
                assert_eq!(sign.to_bits(), clean_sign.to_bits(), "{ctx}: sign");
                assert_eq!(perm, clean_perm, "{ctx}: perm");
                assert_mat_bits_eq(lu_work.as_ref(), clean_lu.as_ref(), &ctx);

                // Pre-salt output ColMut with NaN before solve_with_factor_into.
                let mut x_col = Col::from_fn(n, |_| f64::NAN);
                Lu::solve_with_factor_into(lu_work.as_ref(), &perm, b_col.as_ref(), x_col.as_mut())
                    .unwrap();
                assert_slice_bits_eq(
                    x_col.as_slice(),
                    clean_x_col.as_slice(),
                    &format!("Lu::solve_with_factor_into n={n} {layout_tag} byte={byte:#04x}"),
                );

                // Poison workspace + pre-salt output MatMut before solve_mat_with_factor_into.
                poison_workspace(&mut dirty_ws, min_cap, byte);
                let mut x_mat = Mat::from_fn(n, 5, |_, _| f64::NAN);
                Lu::solve_mat_with_factor_into(
                    lu_work.as_ref(),
                    &perm,
                    b_mat.as_ref(),
                    x_mat.as_mut(),
                    Par::Seq,
                    &mut dirty_ws,
                )
                .unwrap();
                assert_mat_bits_eq(
                    x_mat.as_ref(),
                    clean_x_mat.as_ref(),
                    &format!("Lu::solve_mat_with_factor_into n={n} {layout_tag} byte={byte:#04x}"),
                );
            }
        }
    }
}

#[test]
fn workspace_poison_cholesky_factor_refined_and_row_quad_form() {
    for n in [12, 64] {
        let spd_cm = make_spd(n);
        let spd_rm = spd_cm.to_row_major();
        for (layout_tag, spd_src) in [("col", &spd_cm), ("row", &spd_rm)] {
            let mut clean_ws = Workspace::new();
            let mut clean_work = spd_src.clone();
            Cholesky::factor_in_place(clean_work.as_mut(), Par::Seq, &mut clean_ws).unwrap();
            let min_cap = clean_ws.capacity_bytes();

            let mut dirty_ws = Workspace::new();
            for &byte in &POISON_BYTES {
                poison_workspace(&mut dirty_ws, min_cap, byte);
                let mut work = spd_src.clone();
                Cholesky::factor_in_place(work.as_mut(), Par::Seq, &mut dirty_ws).unwrap();
                assert_mat_bits_eq(
                    work.as_ref(),
                    clean_work.as_ref(),
                    &format!("Cholesky::factor_in_place n={n} {layout_tag} byte={byte:#04x}"),
                );
            }
        }
    }

    // Cholesky::solve_refined_into & EquilibratedCholesky::solve_refined_into on mildly
    // ill-conditioned SPD so iterative refinement steps actively execute.
    let cn = 20;
    let spd = Mat::from_fn(cn, cn, |i, j| {
        let diff = i.abs_diff(j) as f64;
        let base = 0.85_f64.powf(diff);
        if i == j { base + 1e-6 } else { base }
    });
    let chol = Cholesky::factor(spd.as_ref()).unwrap();
    let eq_chol = EquilibratedCholesky::factor(spd.as_ref()).unwrap();
    let rhs = Col::from_fn(cn, |i| ((i * 5 + 1) as f64 * 0.31).sin() + 0.25);

    let mut clean_ref_ws = Workspace::new();
    let mut clean_x = Col::zeros(cn);
    chol.solve_refined_into(
        spd.as_ref(),
        rhs.as_ref(),
        clean_x.as_mut(),
        &mut clean_ref_ws,
    )
    .unwrap();
    let mut clean_eq_ws = Workspace::new();
    let mut clean_eq_x = Col::zeros(cn);
    eq_chol
        .solve_refined_into(
            spd.as_ref(),
            rhs.as_ref(),
            clean_eq_x.as_mut(),
            &mut clean_eq_ws,
        )
        .unwrap();

    let mut dirty_ws = Workspace::new();
    for &byte in &POISON_BYTES {
        poison_workspace(&mut dirty_ws, clean_ref_ws.capacity_bytes(), byte);
        let mut x = Col::from_fn(cn, |_| f64::NAN);
        chol.solve_refined_into(spd.as_ref(), rhs.as_ref(), x.as_mut(), &mut dirty_ws)
            .unwrap();
        assert_slice_bits_eq(
            x.as_slice(),
            clean_x.as_slice(),
            &format!("Cholesky::solve_refined_into byte={byte:#04x}"),
        );

        poison_workspace(&mut dirty_ws, clean_eq_ws.capacity_bytes(), byte);
        let mut eq_x = Col::from_fn(cn, |_| f64::NAN);
        eq_chol
            .solve_refined_into(spd.as_ref(), rhs.as_ref(), eq_x.as_mut(), &mut dirty_ws)
            .unwrap();
        assert_slice_bits_eq(
            eq_x.as_slice(),
            clean_eq_x.as_slice(),
            &format!("EquilibratedCholesky::solve_refined_into byte={byte:#04x}"),
        );
    }

    // Cholesky::row_quad_form_inv_into across multiple row panels (m = 130 > 64) and blocked n = 40.
    let qn = 40;
    let qm = 130;
    let q_spd = make_spd(qn);
    let q_chol = Cholesky::factor(q_spd.as_ref()).unwrap();
    let a_cm = Mat::from_fn(qm, qn, |i, j| {
        (((i * 7 + j * 13) % 23) as f64 - 11.0) * 0.08
    });
    let a_rm = a_cm.to_row_major();

    for (tag, a_ref) in [("col", a_cm.as_ref()), ("row", a_rm.as_ref())] {
        let mut clean_ws = Workspace::new();
        let mut clean_out = vec![0.0_f64; qm];
        q_chol
            .row_quad_form_inv_into(a_ref, &mut clean_out, &mut clean_ws)
            .unwrap();
        let min_cap = clean_ws.capacity_bytes();

        let mut dirty_ws = Workspace::new();
        for &byte in &POISON_BYTES {
            poison_workspace(&mut dirty_ws, min_cap, byte);
            let mut out = vec![f64::NAN; qm];
            q_chol
                .row_quad_form_inv_into(a_ref, &mut out, &mut dirty_ws)
                .unwrap();
            assert_slice_bits_eq(
                &out,
                &clean_out,
                &format!("Cholesky::row_quad_form_inv_into {tag} byte={byte:#04x}"),
            );
        }
    }
}

#[test]
fn workspace_poison_colpiv_qr_and_unpivoted_qr() {
    // 1. ColPivQr::factor_into — both blocked unpivoted fast path AND pivoted fallback.
    let well_cond = Mat::from_fn(90, 56, |i, j| {
        let t = (i as f64 + 0.5) / 90.0;
        let base = ((j + 1) as f64 * t * core::f64::consts::PI).cos();
        base + if i == j { 3.5 } else { 0.0 } + 0.03 * (((i * 7 + j * 13) % 19) as f64 - 9.0)
    });
    let rank_def = Mat::from_fn(44, 18, |i, j| {
        if j == 0 || j == 5 {
            // Dependent / tiny columns force pivoted Householder fallback.
            1e-13 * (i as f64 + 1.0)
        } else {
            (((i * 11 + j * 17 + 3) % 29) as f64 - 14.0) * 0.1 + if i == j { 2.0 } else { 0.0 }
        }
    });

    for (tag, a) in [
        ("unpivoted_fast", &well_cond),
        ("pivoted_fallback", &rank_def),
    ] {
        let mut clean_buf = ColPivQrBuffer::default();
        let mut clean_ws = Workspace::new();
        let clean_qr =
            ColPivQr::factor_into(a.as_ref(), None, Par::Seq, &mut clean_buf, &mut clean_ws)
                .unwrap();
        let clean_r = clean_qr.r_factor().to_owned_mat();
        let clean_perm = clean_qr.pivot_order().to_vec();
        let clean_rank = clean_qr.rank();
        let min_cap = clean_ws.capacity_bytes();

        let mut dirty_buf = ColPivQrBuffer::default();
        let mut dirty_ws = Workspace::new();
        for &byte in &POISON_BYTES {
            poison_workspace(&mut dirty_ws, min_cap, byte);
            let qr =
                ColPivQr::factor_into(a.as_ref(), None, Par::Seq, &mut dirty_buf, &mut dirty_ws)
                    .unwrap();
            let ctx = format!("ColPivQr::factor_into {tag} byte={byte:#04x}");
            assert_eq!(qr.rank(), clean_rank, "{ctx}: rank");
            assert_eq!(qr.pivot_order(), clean_perm.as_slice(), "{ctx}: perm");
            assert_mat_bits_eq(qr.r_factor(), clean_r.as_ref(), &ctx);
        }
    }

    // 2. UnpivotedQr::factor_into + UnpivotedQr::q_cols_into + apply_q_*_in_place.
    let uqr_a = Mat::from_fn(76, 52, |i, j| {
        if i == j {
            3.0
        } else {
            (((i * 19 + j * 7 + 5) % 29) as f64 - 14.0) * 0.04
        }
    });
    let mut clean_ubuf = UnpivotedQrBuffer::new();
    let mut clean_uws = Workspace::new();
    let clean_uqr =
        UnpivotedQr::factor_into(uqr_a.as_ref(), Par::Seq, &mut clean_ubuf, &mut clean_uws)
            .unwrap();
    let clean_ur = clean_uqr.r_factor().to_owned_mat();
    let clean_udiag = clean_uqr.r_diag_abs().to_vec();
    let u_cap = clean_uws.capacity_bytes();

    let mut clean_q_ws = Workspace::new();
    let mut clean_q_slice = Mat::zeros(76, 12);
    clean_uqr
        .q_cols_into(5..17, clean_q_slice.as_mut(), &mut clean_q_ws)
        .unwrap();
    let q_cap = clean_q_ws.capacity_bytes();

    let rhs_orig = Mat::from_fn(76, 6, |i, j| ((i * 3 + j * 5 + 1) % 19) as f64 * 0.1 - 0.8);
    let mut clean_q_rhs = rhs_orig.clone();
    clean_uqr
        .apply_q_left_in_place(clean_q_rhs.as_mut(), &mut clean_q_ws)
        .unwrap();
    let mut clean_qt_rhs = rhs_orig.clone();
    clean_uqr
        .apply_q_transpose_left_in_place(clean_qt_rhs.as_mut(), &mut clean_q_ws)
        .unwrap();

    let mut dirty_ubuf = UnpivotedQrBuffer::new();
    let mut dirty_ws = Workspace::new();
    for &byte in &POISON_BYTES {
        poison_workspace(&mut dirty_ws, u_cap.max(q_cap), byte);
        let uqr =
            UnpivotedQr::factor_into(uqr_a.as_ref(), Par::Seq, &mut dirty_ubuf, &mut dirty_ws)
                .unwrap();
        let ctx = format!("UnpivotedQr::factor_into byte={byte:#04x}");
        assert_mat_bits_eq(uqr.r_factor(), clean_ur.as_ref(), &ctx);
        assert_slice_bits_eq(uqr.r_diag_abs(), &clean_udiag, &ctx);

        poison_workspace(&mut dirty_ws, q_cap, byte);
        let mut q_slice = Mat::from_fn(76, 12, |_, _| f64::NAN);
        uqr.q_cols_into(5..17, q_slice.as_mut(), &mut dirty_ws)
            .unwrap();
        assert_mat_bits_eq(
            q_slice.as_ref(),
            clean_q_slice.as_ref(),
            &format!("UnpivotedQr::q_cols_into byte={byte:#04x}"),
        );

        poison_workspace(&mut dirty_ws, q_cap, byte);
        let mut q_rhs = rhs_orig.clone();
        uqr.apply_q_left_in_place(q_rhs.as_mut(), &mut dirty_ws)
            .unwrap();
        assert_mat_bits_eq(
            q_rhs.as_ref(),
            clean_q_rhs.as_ref(),
            &format!("UnpivotedQr::apply_q_left_in_place byte={byte:#04x}"),
        );

        poison_workspace(&mut dirty_ws, q_cap, byte);
        let mut qt_rhs = rhs_orig.clone();
        uqr.apply_q_transpose_left_in_place(qt_rhs.as_mut(), &mut dirty_ws)
            .unwrap();
        assert_mat_bits_eq(
            qt_rhs.as_ref(),
            clean_qt_rhs.as_ref(),
            &format!("UnpivotedQr::apply_q_transpose_left_in_place byte={byte:#04x}"),
        );
    }
}

#[test]
fn workspace_poison_lyapunov_and_toeplitz_solvers() {
    // 1. solve_discrete_lyapunov_into (small n = 6 and blocked n = 36).
    for n in [6, 36] {
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                0.35 + (i % 4) as f64 * 0.04
            } else {
                (((i * 7 + j * 11 + 1) % 13) as f64 - 6.0) * (0.04 / n as f64)
            }
        });
        let q = make_spd(n);
        let mut clean_ws = Workspace::new();
        let mut clean_out = Mat::zeros(n, n);
        solve_discrete_lyapunov_into(
            a.as_ref(),
            q.as_ref(),
            clean_out.as_mut(),
            Par::Seq,
            &mut clean_ws,
        )
        .unwrap();
        let min_cap = clean_ws.capacity_bytes();

        let mut dirty_ws = Workspace::new();
        for &byte in &POISON_BYTES {
            poison_workspace(&mut dirty_ws, min_cap, byte);
            let mut out = Mat::from_fn(n, n, |_, _| f64::NAN);
            solve_discrete_lyapunov_into(
                a.as_ref(),
                q.as_ref(),
                out.as_mut(),
                Par::Seq,
                &mut dirty_ws,
            )
            .unwrap();
            assert_mat_bits_eq(
                out.as_ref(),
                clean_out.as_ref(),
                &format!("solve_discrete_lyapunov_into n={n} byte={byte:#04x}"),
            );
        }
    }

    // 2. solve_symmetric_toeplitz_into & durbin_toeplitz_into (n = 1 and n = 32).
    for p in [1, 32] {
        let first_col: Vec<f64> = (0..=p).map(|k| 0.72_f64.powi(k as i32)).collect();
        let rhs: Vec<f64> = (0..p).map(|i| ((i * 3 + 1) as f64 * 0.25).cos()).collect();

        let mut clean_toep_ws = Workspace::new();
        let mut clean_toep_out = vec![0.0_f64; p];
        solve_symmetric_toeplitz_into(
            &first_col[..p],
            &rhs,
            &mut clean_toep_out,
            &mut clean_toep_ws,
        )
        .unwrap();
        let toep_cap = clean_toep_ws.capacity_bytes();

        let mut clean_durb_ws = Workspace::new();
        let mut clean_durb_sol = vec![0.0_f64; p];
        let mut clean_durb_refl = vec![0.0_f64; p];
        let clean_res = durbin_toeplitz_into(
            &first_col,
            &mut clean_durb_sol,
            Some(&mut clean_durb_refl),
            &mut clean_durb_ws,
        )
        .unwrap();
        let durb_cap = clean_durb_ws.capacity_bytes();

        let mut dirty_ws = Workspace::new();
        for &byte in &POISON_BYTES {
            poison_workspace(&mut dirty_ws, toep_cap, byte);
            let mut out = vec![f64::NAN; p];
            solve_symmetric_toeplitz_into(&first_col[..p], &rhs, &mut out, &mut dirty_ws).unwrap();
            assert_slice_bits_eq(
                &out,
                &clean_toep_out,
                &format!("solve_symmetric_toeplitz_into p={p} byte={byte:#04x}"),
            );

            poison_workspace(&mut dirty_ws, durb_cap, byte);
            let mut sol = vec![f64::NAN; p];
            let mut refl = vec![f64::NAN; p];
            let res =
                durbin_toeplitz_into(&first_col, &mut sol, Some(&mut refl), &mut dirty_ws).unwrap();
            let ctx = format!("durbin_toeplitz_into p={p} byte={byte:#04x}");
            assert_eq!(res.to_bits(), clean_res.to_bits(), "{ctx}: residual");
            assert_slice_bits_eq(&sol, &clean_durb_sol, &ctx);
            assert_slice_bits_eq(&refl, &clean_durb_refl, &ctx);
        }
    }
}

#[test]
fn padded_matmut_sentinel_preservation_dense_writers() {
    let mut ws = Workspace::new();

    // 1. UnpivotedQr::q_cols_into
    let uqr_a = Mat::from_fn(40, 18, |i, j| {
        if i == j {
            2.5
        } else {
            (((i * 11 + j * 5 + 3) % 17) as f64 - 8.0) * 0.05
        }
    });
    let uqr = UnpivotedQr::factor(uqr_a.as_ref()).unwrap();
    let mut clean_q = Mat::zeros(40, 8);
    uqr.q_cols_into(3..11, clean_q.as_mut(), &mut ws).unwrap();
    for &order in &ORDERS {
        let mut padded = PaddedMat::new(40, 8, order, f64::NAN);
        uqr.q_cols_into(3..11, padded.as_mut(), &mut ws).unwrap();
        let ctx = format!("UnpivotedQr::q_cols_into {order:?}");
        assert_mat_close(padded.as_ref(), clean_q.as_ref(), 1e-12, &ctx);
        padded.assert_sentinels_intact(&ctx);
    }

    // 2. ColPivQr::solve_ls_mat_into (full-rank & rank-deficient) + SmallQr::solve_ls_mat_into
    let qr_full = Mat::from_fn(30, 8, |i, j| {
        if j == 0 {
            1.0
        } else {
            let t = (i as f64 - 15.0) / 15.0;
            t.powi((j % 4 + 1) as i32) + 0.1 * ((i * (j + 3)) as f64).cos()
        }
    });
    let qr_def = Mat::from_fn(30, 8, |i, j| {
        if j == 6 {
            qr_full[(i, 0)] + 2.0 * qr_full[(i, 1)]
        } else {
            qr_full[(i, j)]
        }
    });
    let b_qr = Mat::from_fn(30, 5, |i, c| ((i * 5 + c * 3 + 1) % 19) as f64 * 0.2 - 1.5);

    for (tag, a) in [("full_rank", &qr_full), ("rank_deficient", &qr_def)] {
        let cpqr = ColPivQr::factor_equilibrated(a.as_ref()).unwrap();
        let mut clean_x = Mat::zeros(8, 5);
        cpqr.solve_ls_mat_into(b_qr.as_ref(), clean_x.as_mut(), Par::Seq, &mut ws)
            .unwrap();
        for &order in &ORDERS {
            let mut padded = PaddedMat::new(8, 5, order, f64::NAN);
            cpqr.solve_ls_mat_into(b_qr.as_ref(), padded.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let ctx = format!("ColPivQr::solve_ls_mat_into {tag} {order:?}");
            assert_mat_close(padded.as_ref(), clean_x.as_ref(), 1e-12, &ctx);
            padded.assert_sentinels_intact(&ctx);
        }
    }

    let mut clean_small = Mat::zeros(8, 5);
    SmallQr::solve_ls_mat_into(
        qr_full.as_ref(),
        b_qr.as_ref(),
        SmallQr::DEFAULT_RANK_TOL,
        clean_small.as_mut(),
        &mut ws,
    )
    .unwrap();
    for &order in &ORDERS {
        let mut padded = PaddedMat::new(8, 5, order, f64::NAN);
        SmallQr::solve_ls_mat_into(
            qr_full.as_ref(),
            b_qr.as_ref(),
            SmallQr::DEFAULT_RANK_TOL,
            padded.as_mut(),
            &mut ws,
        )
        .unwrap();
        let ctx = format!("SmallQr::solve_ls_mat_into {order:?}");
        assert_mat_close(padded.as_ref(), clean_small.as_ref(), 1e-12, &ctx);
        padded.assert_sentinels_intact(&ctx);
    }

    // 3. Lu::solve_mat_into, Lu::solve_mat_with_factor_into, and Cholesky::solve_mat_into
    for &(n, nrhs) in &[(12, 5), (40, 6)] {
        let a_lu = make_nonsym(n);
        let lu = Lu::factor(a_lu.as_ref()).unwrap();
        let a_spd = make_spd(n);
        let chol = Cholesky::factor(a_spd.as_ref()).unwrap();
        let rhs = Mat::from_fn(n, nrhs, |i, j| {
            ((i * 7 + j * 13 + 2) % 23) as f64 * 0.1 - 1.0
        });

        let mut clean_lu_x = Mat::zeros(n, nrhs);
        lu.solve_mat_into(rhs.as_ref(), clean_lu_x.as_mut(), Par::Seq, &mut ws)
            .unwrap();

        let mut clean_chol_x = Mat::zeros(n, nrhs);
        chol.solve_mat_into(rhs.as_ref(), clean_chol_x.as_mut(), Par::Seq, &mut ws)
            .unwrap();

        for &order in &ORDERS {
            let mut pad_lu = PaddedMat::new(n, nrhs, order, f64::NAN);
            lu.solve_mat_into(rhs.as_ref(), pad_lu.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let ctx = format!("Lu::solve_mat_into ({n}x{nrhs}) {order:?}");
            assert_mat_close(pad_lu.as_ref(), clean_lu_x.as_ref(), 1e-12, &ctx);
            pad_lu.assert_sentinels_intact(&ctx);

            let mut pad_lu_wf = PaddedMat::new(n, nrhs, order, f64::NAN);
            Lu::solve_mat_with_factor_into(
                lu.factors(),
                lu.row_permutation(),
                rhs.as_ref(),
                pad_lu_wf.as_mut(),
                Par::Seq,
                &mut ws,
            )
            .unwrap();
            let ctx = format!("Lu::solve_mat_with_factor_into ({n}x{nrhs}) {order:?}");
            assert_mat_close(pad_lu_wf.as_ref(), clean_lu_x.as_ref(), 1e-12, &ctx);
            pad_lu_wf.assert_sentinels_intact(&ctx);

            let mut pad_chol = PaddedMat::new(n, nrhs, order, f64::NAN);
            chol.solve_mat_into(rhs.as_ref(), pad_chol.as_mut(), Par::Seq, &mut ws)
                .unwrap();
            let ctx = format!("Cholesky::solve_mat_into ({n}x{nrhs}) {order:?}");
            assert_mat_close(pad_chol.as_ref(), clean_chol_x.as_ref(), 1e-12, &ctx);
            pad_chol.assert_sentinels_intact(&ctx);
        }
    }
}
