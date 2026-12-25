//! Adversarial sparse verification suite:
//! - `kryst`-style 9-family SpMV/SpMM stress (`f32` and `f64`) with pre-salted `NaN` overwrite;
//! - CSC/CSR structural canonicalization, duplicates, explicit zeros, OOB/bad-ptr rejections, and
//!   `CsrStorage::slice_rows` with nonzero `base_offset`;
//! - Pathological 52-node clique/bridge AMD (`gh_258`-class), 1e12-graded & disconnected sparse
//!   SPD Cholesky, unread upper-triangle CSC & padded `BandedCholesky` hygiene;
//! - Matrix-free and CSC PCG edge cases (exact `x0`, indefinite operator, non-SPD/asymmetric
//!   preconditioner, max-iters failure, and `1x1` with poisoned workspace).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    reason = "integration test fixtures have statically valid shapes and finite inputs"
)]

use linearspan_blas as _;
use linearspan_core::{CsrStorage, Error, Mat, MatMut, Workspace, l2_norm};
use linearspan_sparse::{
    BandedCholesky, CscMat, CscView, CsrMat, CsrView, SparseCholesky, amd_order, amd_order_csc,
    amd_order_with_dense_factor, banded_spd_trace_ainv_b_with_workspace, pcg_op_workspace_bytes,
    pcg_workspace_bytes, solve_spd_cg_into, solve_spd_cg_op_into,
    solve_spd_cg_op_unpreconditioned_into, spmm_csr_into, spmm_csr_view_into, spmv_csc,
    spmv_csc_into, spmv_csr, spmv_csr_into, spmv_t_csc_into, spmv_t_csr_into, strict_lnz_for_order,
};

const SALTS: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
const POISON_BYTES: [u8; 3] = [0x00, 0x3F, 0xFF];
const SENTINEL_BITS: u64 = 0x7ff8_1234_5678_9abc;

struct FamilySpec {
    name: &'static str,
    nrows: usize,
    ncols: usize,
    triplets: Vec<(usize, usize, f64)>,
}

struct FamilyMats {
    csc_f64: CscMat,
    csc_f32_ptr: Vec<usize>,
    csc_f32_rows: Vec<usize>,
    csc_f32_vals: Vec<f32>,
    csr_f64: CsrMat<f64>,
    csr_f32: CsrMat<f32>,
    dense_f64: Vec<f64>,
    dense_f32: Vec<f64>,
}

fn canonical_triplets_to_csc_csr(
    nrows: usize,
    ncols: usize,
    triplets: &[(usize, usize, f64)],
) -> FamilyMats {
    // Build canonical CSC (f64) and matching f32 CSC arrays.
    let csc_f64 = CscMat::from_triplets(nrows, ncols, triplets).unwrap();
    let csc_f32_ptr = csc_f64.col_ptr().to_vec();
    let csc_f32_rows = csc_f64.row_idx().to_vec();
    let csc_f32_vals: Vec<f32> = csc_f64.values().iter().map(|&v| v as f32).collect();

    // Build canonical CSR (f64 and f32) from coalesced CSC entries.
    let mut row_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); nrows];
    let mut dense_f64 = vec![0.0_f64; nrows * ncols];
    let mut dense_f32 = vec![0.0_f64; nrows * ncols];
    for col in 0..ncols {
        if let Some((rows, vals)) = csc_f64.col_entries(col) {
            for (&row, &val) in rows.iter().zip(vals.iter()) {
                row_entries[row].push((col as u32, val));
                dense_f64[row * ncols + col] = val;
                dense_f32[row * ncols + col] = f64::from(val as f32);
            }
        }
    }
    let mut indptr = Vec::with_capacity(nrows + 1);
    let mut indices = Vec::with_capacity(csc_f64.nnz());
    let mut vals_f64 = Vec::with_capacity(csc_f64.nnz());
    let mut vals_f32 = Vec::with_capacity(csc_f64.nnz());
    indptr.push(0);
    for row in &mut row_entries {
        row.sort_by_key(|&(c, _)| c);
        for &(c, v) in row.iter() {
            indices.push(c);
            vals_f64.push(v);
            vals_f32.push(v as f32);
        }
        indptr.push(indices.len());
    }

    let csr_f64 = CsrMat::new(nrows, ncols, indptr.clone(), indices.clone(), vals_f64).unwrap();
    let csr_f32 = CsrMat::new(nrows, ncols, indptr, indices, vals_f32).unwrap();
    FamilyMats {
        csc_f64,
        csc_f32_ptr,
        csc_f32_rows,
        csc_f32_vals,
        csr_f64,
        csr_f32,
        dense_f64,
        dense_f32,
    }
}

fn build_nine_kryst_families() -> Vec<FamilySpec> {
    let mut families = Vec::with_capacity(10);

    // 1. diagonal
    {
        let n = 24;
        let triplets = (0..n)
            .map(|i| (i, i, ((i % 7) as f64 - 3.0) * 0.5 + 1.25))
            .collect();
        families.push(FamilySpec {
            name: "diagonal",
            nrows: n,
            ncols: n,
            triplets,
        });
    }

    // 2. stencil_5 (2D 5-point Laplacian on 5x5 grid)
    {
        let g = 5;
        let n = g * g;
        let mut triplets = Vec::new();
        for r in 0..g {
            for c in 0..g {
                let u = r * g + c;
                triplets.push((u, u, 4.0));
                if r > 0 {
                    triplets.push((u, (r - 1) * g + c, -1.0));
                }
                if r + 1 < g {
                    triplets.push((u, (r + 1) * g + c, -1.0));
                }
                if c > 0 {
                    triplets.push((u, r * g + (c - 1), -1.0));
                }
                if c + 1 < g {
                    triplets.push((u, r * g + (c + 1), -1.0));
                }
            }
        }
        families.push(FamilySpec {
            name: "stencil_5",
            nrows: n,
            ncols: n,
            triplets,
        });
    }

    // 3. stencil_7 (3D 7-point Laplacian on 3x3x3 grid)
    {
        let g = 3;
        let n = g * g * g;
        let mut triplets = Vec::new();
        for z in 0..g {
            for y in 0..g {
                for x in 0..g {
                    let u = (z * g + y) * g + x;
                    triplets.push((u, u, 6.0));
                    if x > 0 {
                        triplets.push((u, u - 1, -1.0));
                    }
                    if x + 1 < g {
                        triplets.push((u, u + 1, -1.0));
                    }
                    if y > 0 {
                        triplets.push((u, u - g, -1.0));
                    }
                    if y + 1 < g {
                        triplets.push((u, u + g, -1.0));
                    }
                    if z > 0 {
                        triplets.push((u, u - g * g, -1.0));
                    }
                    if z + 1 < g {
                        triplets.push((u, u + g * g, -1.0));
                    }
                }
            }
        }
        families.push(FamilySpec {
            name: "stencil_7",
            nrows: n,
            ncols: n,
            triplets,
        });
    }

    // 4. irregular (hub rows + sparse tail rows)
    {
        let (m, n) = (28, 24);
        let mut triplets = Vec::new();
        for j in 0..n {
            triplets.push((0, j, 0.25 * (j as f64 + 1.0)));
            if j % 2 == 0 {
                triplets.push((1, j, -0.5 + 0.125 * (j as f64)));
            }
        }
        for i in 2..m {
            let deg = (i % 5) + 1;
            for d in 0..deg {
                let j = (i * 7 + d * 5) % n;
                triplets.push((i, j, ((i + j) % 9) as f64 * 0.25 - 1.0));
            }
        }
        families.push(FamilySpec {
            name: "irregular",
            nrows: m,
            ncols: n,
            triplets,
        });
    }

    // 5. fixed_rows (exact fixed nnz = 4 per row)
    {
        let (m, n) = (24, 20);
        let mut triplets = Vec::new();
        for i in 0..m {
            for k in 0..4 {
                let j = (i * 3 + k * 5) % n;
                triplets.push((i, j, 0.5 * ((k + 1) as f64) - 1.125));
            }
        }
        families.push(FamilySpec {
            name: "fixed_rows",
            nrows: m,
            ncols: n,
            triplets,
        });
    }

    // 6. empty_rows (first, middle, consecutive, and last rows empty + empty cols)
    {
        let (m, n) = (26, 19);
        let mut triplets = Vec::new();
        for i in 0..m {
            if i == 0 || i == m - 1 || i % 3 == 0 || (10..=13).contains(&i) {
                continue;
            }
            for k in 0..3 {
                let j = (i * 2 + k * 4) % n;
                if j == 0 || j == n - 1 {
                    continue;
                }
                triplets.push((i, j, ((i * 5 + j) % 11) as f64 * 0.25 - 1.25));
            }
        }
        families.push(FamilySpec {
            name: "empty_rows",
            nrows: m,
            ncols: n,
            triplets,
        });
    }

    // 7. structurally_symmetric (symmetric pattern, nonsymmetric numeric values)
    {
        let n = 22;
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, 2.5 + 0.125 * (i as f64)));
            for step in [1, 4, 9] {
                if i + step < n {
                    triplets.push((i, i + step, 0.375 * (step as f64)));
                    triplets.push((i + step, i, -0.625 * (step as f64)));
                }
            }
        }
        families.push(FamilySpec {
            name: "structurally_symmetric",
            nrows: n,
            ncols: n,
            triplets,
        });
    }

    // 8. nonsymmetric (rectangular nonsymmetric pattern)
    {
        let (m, n) = (21, 29);
        let mut triplets = Vec::new();
        for i in 0..m {
            for k in 0..5 {
                let j = (i * 11 + k * 7 + 3) % n;
                triplets.push((i, j, (((i * 3 + j * 5) % 17) as f64 - 8.0) * 0.25));
            }
        }
        families.push(FamilySpec {
            name: "nonsymmetric",
            nrows: m,
            ncols: n,
            triplets,
        });
    }

    // 9a. all_zero (nnz == 0)
    families.push(FamilySpec {
        name: "all_zero",
        nrows: 15,
        ncols: 11,
        triplets: Vec::new(),
    });

    // 9b. all_zero_explicit (explicit stored 0.0 entries)
    families.push(FamilySpec {
        name: "all_zero_explicit",
        nrows: 12,
        ncols: 10,
        triplets: vec![(0, 0, 0.0), (5, 4, 0.0), (11, 9, 0.0)],
    });

    families
}

fn dense_spmv(a: &[f64], nrows: usize, ncols: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; nrows];
    for (i, yi) in y.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            acc += a[i * ncols + j] * xj;
        }
        *yi = acc;
    }
    y
}

fn dense_spmv_t(a: &[f64], nrows: usize, ncols: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; ncols];
    for (i, &xi) in x.iter().enumerate().take(nrows) {
        for (j, yj) in y.iter_mut().enumerate() {
            *yj += a[i * ncols + j] * xi;
        }
    }
    y
}

fn dense_spmm(a: &[f64], nrows: usize, ncols: usize, b: &[f64], b_ncols: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; nrows * b_ncols];
    for i in 0..nrows {
        for k in 0..ncols {
            let aik = a[i * ncols + k];
            for j in 0..b_ncols {
                c[i * b_ncols + j] += aik * b[k * b_ncols + j];
            }
        }
    }
    c
}

fn assert_vec_close(got: &[f64], want: &[f64], tol: f64, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{ctx}: non-finite at [{idx}]: {g:?}");
        let scale = w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol * scale,
            "{ctx}: mismatch at [{idx}]: got={g:e} want={w:e}"
        );
    }
}

#[test]
fn kryst_nine_family_spmv_and_spmm_stress_f64_and_f32_with_nan_overwrite() {
    let families = build_nine_kryst_families();
    let sentinel = f64::from_bits(SENTINEL_BITS);

    for fam in &families {
        let (m, n) = (fam.nrows, fam.ncols);
        let mats = canonical_triplets_to_csc_csr(m, n, &fam.triplets);
        let csc_f64 = &mats.csc_f64;
        let csr_f64 = &mats.csr_f64;
        let csr_f32 = &mats.csr_f32;
        let dense_f64 = &mats.dense_f64;
        let dense_f32 = &mats.dense_f32;
        let csc_f32 = CscView::new(
            m,
            n,
            &mats.csc_f32_ptr,
            &mats.csc_f32_rows,
            &mats.csc_f32_vals,
        )
        .unwrap();

        let x_n: Vec<f64> = (0..n)
            .map(|j| ((j * 5 + 1) % 13) as f64 * 0.25 - 1.5)
            .collect();
        let x_m: Vec<f64> = (0..m)
            .map(|i| ((i * 7 + 2) % 11) as f64 * 0.25 - 1.25)
            .collect();

        let want_ax_f64 = dense_spmv(dense_f64, m, n, &x_n);
        let want_atx_f64 = dense_spmv_t(dense_f64, m, n, &x_m);
        let want_ax_f32 = dense_spmv(dense_f32, m, n, &x_n);
        let want_atx_f32 = dense_spmv_t(dense_f32, m, n, &x_m);

        // Allocating wrappers
        assert_vec_close(
            &spmv_csc(csc_f64.as_view(), &x_n).unwrap(),
            &want_ax_f64,
            1e-12,
            &format!("{} spmv_csc f64", fam.name),
        );
        assert_vec_close(
            &spmv_csc(csc_f32, &x_n).unwrap(),
            &want_ax_f32,
            1e-12,
            &format!("{} spmv_csc f32", fam.name),
        );
        assert_vec_close(
            &spmv_csr(csr_f64.as_view(), &x_n).unwrap(),
            &want_ax_f64,
            1e-12,
            &format!("{} spmv_csr f64", fam.name),
        );
        assert_vec_close(
            &spmv_csr(csr_f32.as_view(), &x_n).unwrap(),
            &want_ax_f32,
            1e-12,
            &format!("{} spmv_csr f32", fam.name),
        );

        // Pre-salted NaN / +Inf / -Inf overwrite checks for all *_into SpMV routines
        for &salt in &SALTS {
            let mut y_m = vec![salt; m];
            spmv_csc_into(csc_f64.as_view(), &x_n, &mut y_m).unwrap();
            assert_vec_close(
                &y_m,
                &want_ax_f64,
                1e-12,
                &format!("{} spmv_csc_into f64 salt={salt:?}", fam.name),
            );

            y_m.fill(salt);
            spmv_csc_into(csc_f32, &x_n, &mut y_m).unwrap();
            assert_vec_close(
                &y_m,
                &want_ax_f32,
                1e-12,
                &format!("{} spmv_csc_into f32 salt={salt:?}", fam.name),
            );

            y_m.fill(salt);
            spmv_csr_into(csr_f64.as_view(), &x_n, &mut y_m).unwrap();
            assert_vec_close(
                &y_m,
                &want_ax_f64,
                1e-12,
                &format!("{} spmv_csr_into f64 salt={salt:?}", fam.name),
            );

            y_m.fill(salt);
            spmv_csr_into(csr_f32.as_view(), &x_n, &mut y_m).unwrap();
            assert_vec_close(
                &y_m,
                &want_ax_f32,
                1e-12,
                &format!("{} spmv_csr_into f32 salt={salt:?}", fam.name),
            );

            let mut y_n = vec![salt; n];
            spmv_t_csc_into(csc_f64.as_view(), &x_m, &mut y_n).unwrap();
            assert_vec_close(
                &y_n,
                &want_atx_f64,
                1e-12,
                &format!("{} spmv_t_csc_into f64 salt={salt:?}", fam.name),
            );

            y_n.fill(salt);
            spmv_t_csc_into(csc_f32, &x_m, &mut y_n).unwrap();
            assert_vec_close(
                &y_n,
                &want_atx_f32,
                1e-12,
                &format!("{} spmv_t_csc_into f32 salt={salt:?}", fam.name),
            );

            y_n.fill(salt);
            spmv_t_csr_into(csr_f64.as_view(), &x_m, &mut y_n).unwrap();
            assert_vec_close(
                &y_n,
                &want_atx_f64,
                1e-12,
                &format!("{} spmv_t_csr_into f64 salt={salt:?}", fam.name),
            );

            y_n.fill(salt);
            spmv_t_csr_into(csr_f32.as_view(), &x_m, &mut y_n).unwrap();
            assert_vec_close(
                &y_n,
                &want_atx_f32,
                1e-12,
                &format!("{} spmv_t_csr_into f32 salt={salt:?}", fam.name),
            );
        }

        // SpMM (flat row-major + strided view with padded sentinel preservation) across column widths
        for b_ncols in [1, 3, 5, 9] {
            let b_rm: Vec<f64> = (0..n * b_ncols)
                .map(|idx| ((idx * 7 + 3) % 19) as f64 * 0.2 - 1.8)
                .collect();
            let want_c_f64 = dense_spmm(dense_f64, m, n, &b_rm, b_ncols);
            let want_c_f32 = dense_spmm(dense_f32, m, n, &b_rm, b_ncols);

            let mut out_rm = vec![f64::NAN; m * b_ncols];
            spmm_csr_into(csr_f64.as_view(), &b_rm, b_ncols, &mut out_rm).unwrap();
            assert_vec_close(
                &out_rm,
                &want_c_f64,
                1e-12,
                &format!("{} spmm_csr_into f64 nrhs={b_ncols}", fam.name),
            );

            out_rm.fill(f64::NEG_INFINITY);
            spmm_csr_into(csr_f32.as_view(), &b_rm, b_ncols, &mut out_rm).unwrap();
            assert_vec_close(
                &out_rm,
                &want_c_f32,
                1e-12,
                &format!("{} spmm_csr_into f32 nrhs={b_ncols}", fam.name),
            );

            // Strided column-major B and padded row-major out with sentinel guard slots.
            let b_cm = Mat::from_fn(n, b_ncols, |r, c| b_rm[r * b_ncols + c]);
            let ld = b_ncols + 3;
            let mut pad_buf = vec![sentinel; m * ld + 4];
            for i in 0..m {
                for j in 0..b_ncols {
                    pad_buf[2 + i * ld + j] = f64::NAN;
                }
            }
            {
                let out_view =
                    MatMut::from_strided_slice_mut(&mut pad_buf[2..], m, b_ncols, ld, 1).unwrap();
                spmm_csr_view_into(csr_f64.as_view(), b_cm.as_ref(), out_view).unwrap();
            }
            for i in 0..m {
                for j in 0..b_ncols {
                    let g = pad_buf[2 + i * ld + j];
                    let w = want_c_f64[i * b_ncols + j];
                    assert!(
                        (g - w).abs() <= 1e-12 * w.abs().max(1.0),
                        "{} spmm_csr_view_into f64 ({i},{j})",
                        fam.name
                    );
                }
                for p in b_ncols..ld {
                    assert_eq!(pad_buf[2 + i * ld + p].to_bits(), SENTINEL_BITS);
                }
            }
            assert_eq!(pad_buf[0].to_bits(), SENTINEL_BITS);
            assert_eq!(pad_buf[1].to_bits(), SENTINEL_BITS);
            assert_eq!(pad_buf[2 + m * ld].to_bits(), SENTINEL_BITS);
            assert_eq!(pad_buf[3 + m * ld].to_bits(), SENTINEL_BITS);

            // Same check for f32 CSR view.
            for i in 0..m {
                for j in 0..b_ncols {
                    pad_buf[2 + i * ld + j] = f64::INFINITY;
                }
            }
            {
                let out_view =
                    MatMut::from_strided_slice_mut(&mut pad_buf[2..], m, b_ncols, ld, 1).unwrap();
                spmm_csr_view_into(csr_f32.as_view(), b_cm.as_ref(), out_view).unwrap();
            }
            for i in 0..m {
                for j in 0..b_ncols {
                    let g = pad_buf[2 + i * ld + j];
                    let w = want_c_f32[i * b_ncols + j];
                    assert!(
                        (g - w).abs() <= 1e-12 * w.abs().max(1.0),
                        "{} spmm_csr_view_into f32 ({i},{j})",
                        fam.name
                    );
                }
                for p in b_ncols..ld {
                    assert_eq!(pad_buf[2 + i * ld + p].to_bits(), SENTINEL_BITS);
                }
            }
        }
    }
}

#[test]
fn csc_csr_structural_adversarial_checks_and_slice_rows_offset() {
    // 1. CscMat::from_triplets: duplicates (incl. exact cancellation to 0.0), unsorted, explicit 0.0,
    //    empty rows & columns.
    let triplets = [
        (3, 4, 2.0),
        (1, 1, 5.0),
        (0, 2, 0.0),
        (1, 1, -5.0), // cancels exactly to 0.0 and remains in pattern
        (3, 4, 1.5),
        (1, 4, -0.75),
    ];
    let csc = CscMat::from_triplets(5, 6, &triplets).unwrap();
    assert_eq!(csc.nnz(), 4);
    assert_eq!(csc.get(1, 1), Some(0.0));
    assert_eq!(csc.get(0, 2), Some(0.0));
    assert_eq!(csc.get(3, 4), Some(3.5));
    assert_eq!(csc.get(1, 4), Some(-0.75));
    assert_eq!(csc.get(0, 0), None);
    // Empty columns 0, 3, 5
    assert_eq!(csc.col_entries(0), Some((&[][..], &[][..])));
    assert_eq!(csc.col_entries(3), Some((&[][..], &[][..])));
    assert_eq!(csc.col_entries(5), Some((&[][..], &[][..])));
    // Canonical strictly increasing rows in column 4
    assert_eq!(csc.col_entries(4), Some((&[1, 3][..], &[-0.75, 3.5][..])));

    // OOB, non-finite, and overflowing duplicate sum rejections
    assert!(matches!(
        CscMat::from_triplets(3, 3, &[(3, 0, 1.0)]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CscMat::from_triplets(3, 3, &[(0, 3, 1.0)]),
        Err(Error::InvalidInput { .. })
    ));
    for bad in SALTS {
        assert!(matches!(
            CscMat::from_triplets(2, 2, &[(0, 1, bad)]),
            Err(Error::NonFiniteInput { .. })
        ));
    }
    assert!(matches!(
        CscMat::from_triplets(2, 2, &[(0, 0, f64::MAX), (0, 0, f64::MAX)]),
        Err(Error::NumericalInstability { .. })
    ));

    // 2. CscView::new structural rejections
    assert!(matches!(
        CscView::new(2, 2, &[0, 1], &[0], &[1.0]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        CscView::new(2, 2, &[1, 1, 1], &[], &[] as &[f64]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CscView::new(2, 2, &[0, 2, 1], &[0], &[1.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CscView::new(2, 2, &[0, 1, 2], &[0], &[1.0, 2.0]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        CscView::new(2, 2, &[0, 1, 2], &[0, 1], &[1.0]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        CscView::new(2, 2, &[0, 1, 1], &[2], &[1.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CscView::new(3, 2, &[0, 2, 2], &[2, 1], &[1.0, 2.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CscView::new(3, 2, &[0, 2, 2], &[1, 1], &[1.0, 2.0]),
        Err(Error::InvalidInput { .. })
    ));

    // 3. CsrView::new structural rejections
    assert!(matches!(
        CsrView::new(2, 2, &[0, 1], &[0], &[1.0]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        CsrView::new(2, 2, &[0, 2, 1], &[0], &[1.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CsrView::new(2, 2, &[0, 1, 3], &[0, 1], &[1.0, 2.0]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        CsrView::new(2, 2, &[0, 1, 1], &[2], &[1.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CsrView::new(2, 3, &[0, 2, 2], &[2, 1], &[1.0, 2.0]),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        CsrView::new(2, 3, &[0, 2, 2], &[1, 1], &[1.0, 2.0]),
        Err(Error::InvalidInput { .. })
    ));

    // 4. Empty 0xN, Nx0, and 0x0 views succeed cleanly in SpMV and SpMM
    for &(r, c) in &[(0, 0), (0, 4), (4, 0)] {
        let csc_e = CscMat::zeros(r, c).unwrap();
        let csr_e = CsrMat::<f64>::zeros(r, c).unwrap();
        let x = vec![1.0_f64; c];
        let mut y = vec![f64::NAN; r];
        spmv_csc_into(csc_e.as_view(), &x, &mut y).unwrap();
        assert!(y.iter().all(|&v| v == 0.0));
        y.fill(f64::NAN);
        spmv_csr_into(csr_e.as_view(), &x, &mut y).unwrap();
        assert!(y.iter().all(|&v| v == 0.0));
        let b = vec![1.0_f64; c * 3];
        let mut out = vec![f64::NAN; r * 3];
        spmm_csr_into(csr_e.as_view(), &b, 3, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    // 5. CsrStorage::slice_rows with nonzero base_offset -> CsrView -> SpMV / SpMM / dense scatter
    let indptr = vec![0, 2, 2, 4, 7, 8, 10];
    let indices: Vec<u32> = vec![0, 3, 1, 4, 0, 2, 4, 3, 1, 2];
    let values_f64 = vec![1.0, -2.0, 3.5, 0.5, -1.5, 2.0, 4.0, 1.25, -0.5, 3.0];
    let values_f32: Vec<f32> = values_f64.iter().map(|&v| v as f32).collect();

    let storage_f64 = CsrStorage::new(6, 5, &indptr, &indices, &values_f64).unwrap();
    let sliced_f64 = storage_f64.slice_rows(2..5).unwrap();
    assert_eq!(sliced_f64.base_offset(), 2);
    assert_eq!(sliced_f64.nrows(), 3);
    assert_eq!(sliced_f64.ncols(), 5);
    let (bad_start, bad_end) = (4, 2);
    assert!(matches!(
        storage_f64.slice_rows(bad_start..bad_end),
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        storage_f64.slice_rows(0..7),
        Err(Error::InvalidInput { .. })
    ));

    let mut dense_slice = vec![f64::NAN; 3 * 5];
    sliced_f64
        .to_dense_row_major_f64_into(&mut dense_slice)
        .unwrap();
    let view_f64 = CsrView::new(
        sliced_f64.nrows(),
        sliced_f64.ncols(),
        sliced_f64.indptr(),
        sliced_f64.indices(),
        sliced_f64.values(),
    )
    .unwrap();
    assert_eq!(view_f64.base_offset(), 2);

    let x = [1.0, -2.0, 0.5, 3.0, -1.5];
    let want_y = dense_spmv(&dense_slice, 3, 5, &x);
    let mut got_y = [f64::NAN; 3];
    spmv_csr_into(view_f64, &x, &mut got_y).unwrap();
    assert_vec_close(&got_y, &want_y, 1e-14, "sliced CsrView spmv_csr_into f64");

    let x_t = [0.75, -1.25, 2.0];
    let want_yt = dense_spmv_t(&dense_slice, 3, 5, &x_t);
    let mut got_yt = [f64::NAN; 5];
    spmv_t_csr_into(view_f64, &x_t, &mut got_yt).unwrap();
    assert_vec_close(
        &got_yt,
        &want_yt,
        1e-14,
        "sliced CsrView spmv_t_csr_into f64",
    );

    let b_mat = Mat::from_fn(5, 4, |i, j| ((i * 3 + j + 1) as f64) * 0.5 - 1.0);
    let mut b_flat = Vec::with_capacity(20);
    for i in 0..5 {
        for j in 0..4 {
            b_flat.push(b_mat[(i, j)]);
        }
    }
    let want_mm = dense_spmm(&dense_slice, 3, 5, &b_flat, 4);
    let mut got_mm = Mat::from_fn(3, 4, |_, _| f64::NAN);
    spmm_csr_view_into(view_f64, b_mat.as_ref(), got_mm.as_mut()).unwrap();
    for i in 0..3 {
        for j in 0..4 {
            assert!(
                (got_mm[(i, j)] - want_mm[i * 4 + j]).abs() <= 1e-13,
                "sliced CsrView spmm_csr_view_into ({i},{j})"
            );
        }
    }

    // Same nonzero base_offset check for f32 CSR via CsrMat::slice_rows
    let csr_f32 = CsrMat::new(6, 5, indptr, indices, values_f32).unwrap();
    let view_f32 = csr_f32.slice_rows(2..5).unwrap();
    assert_eq!(view_f32.base_offset(), 2);
    got_y.fill(f64::INFINITY);
    spmv_csr_into(view_f32, &x, &mut got_y).unwrap();
    assert_vec_close(&got_y, &want_y, 1e-14, "sliced CsrView spmv_csr_into f32");
}

fn direct_elimination_lnz(mut adj: Vec<Vec<bool>>, perm: &[usize]) -> usize {
    let mut lnz = 0;
    for &pivot in perm {
        let neighbors: Vec<usize> = adj[pivot]
            .iter()
            .enumerate()
            .filter_map(|(i, &linked)| linked.then_some(i))
            .collect();
        lnz += 1 + neighbors.len();
        for (k, &i) in neighbors.iter().enumerate() {
            adj[i][pivot] = false;
            for &j in &neighbors[..k] {
                adj[i][j] = true;
                adj[j][i] = true;
            }
        }
    }
    lnz
}

#[test]
fn pathological_amd_52_node_clique_bridge_and_graded_disconnected_cholesky() {
    // 1. gh_258-class 52-node clique/bridge graph:
    //    - Clique A: 0..18
    //    - Clique B: 18..36
    //    - Separator clique C: 36..46 linked to 10..18 and 18..26
    //    - 6 hub/pendant nodes 46..52 linking subsets across A, B, C
    let n = 52;
    let mut adj = vec![vec![false; n]; n];
    let mut connect = |u: usize, v: usize| {
        if u != v {
            adj[u][v] = true;
            adj[v][u] = true;
        }
    };
    for i in 0..18 {
        for j in (i + 1)..18 {
            connect(i, j);
        }
    }
    for i in 18..36 {
        for j in (i + 1)..36 {
            connect(i, j);
        }
    }
    for i in 36..46 {
        for j in (i + 1)..46 {
            connect(i, j);
        }
        for u in 10..18 {
            connect(i, u);
        }
        for u in 18..26 {
            connect(i, u);
        }
    }
    // Asymmetric hub/bridge degrees in 46..52
    for u in 0..46 {
        connect(46, u); // high-degree hub
        if u % 2 == 0 {
            connect(47, u);
        }
        if u % 3 == 0 {
            connect(48, u);
        }
    }
    connect(49, 0);
    connect(49, 35);
    connect(50, 49);
    connect(51, 36);
    connect(51, 46);

    let mut triplets = Vec::new();
    for (j, col) in adj.iter().enumerate() {
        let deg = col.iter().filter(|&&b| b).count();
        triplets.push((j, j, (deg as f64) + 5.0));
        for (i, &linked) in col.iter().enumerate() {
            if linked {
                triplets.push((i, j, -0.25));
            }
        }
    }
    let csc_full = CscMat::from_triplets(n, n, &triplets).unwrap();

    for &dense_factor in &[1.0, 2.5, 10.0, f64::INFINITY] {
        let ord =
            amd_order_with_dense_factor(n, csc_full.col_ptr(), csc_full.row_idx(), dense_factor)
                .unwrap();
        assert_eq!(ord.perm().len(), n);
        assert_eq!(ord.inv_perm().len(), n);
        for (k, &v) in ord.perm().iter().enumerate() {
            assert_eq!(ord.inv_perm()[v], k);
        }
        let strict =
            strict_lnz_for_order(n, csc_full.col_ptr(), csc_full.row_idx(), ord.perm()).unwrap();
        assert_eq!(strict + n, ord.estimated_lnz());
        assert_eq!(
            direct_elimination_lnz(adj.clone(), ord.perm()),
            ord.estimated_lnz()
        );
    }
    let ord_default = amd_order(n, csc_full.col_ptr(), csc_full.row_idx()).unwrap();
    assert_eq!(ord_default, amd_order_csc(csc_full.as_view()).unwrap());

    // Solve the 52-node SPD system via SparseCholesky.
    let chol_52 = SparseCholesky::factor(&csc_full).unwrap();
    let x_true_52: Vec<f64> = (0..n)
        .map(|i| ((i * 7 + 1) % 13) as f64 * 0.25 - 1.5)
        .collect();
    let b_52 = spmv_csc(csc_full.as_view(), &x_true_52).unwrap();
    let x_52 = chol_52.solve(&b_52).unwrap();
    let diff_52: Vec<f64> = x_52
        .iter()
        .zip(x_true_52.iter())
        .map(|(a, b)| a - b)
        .collect();
    assert!(l2_norm(&diff_52) <= 1e-12 * l2_norm(&x_true_52));

    // 2. 10^12-graded sparse SPD Cholesky + solve_into workspace byte poisoning.
    let gn = 40;
    let d_scale: Vec<f64> = (0..gn)
        .map(|i| 10.0_f64.powf(-6.0 + 12.0 * (i as f64) / ((gn - 1) as f64)))
        .collect();
    let mut g_triplets = Vec::new();
    for i in 0..gn {
        g_triplets.push((i, i, 5.0 * d_scale[i] * d_scale[i]));
        if i + 1 < gn {
            let v = -d_scale[i] * d_scale[i + 1];
            g_triplets.push((i, i + 1, v));
            g_triplets.push((i + 1, i, v));
        }
        if i + 5 < gn {
            let v = -0.35 * d_scale[i] * d_scale[i + 5];
            g_triplets.push((i, i + 5, v));
            g_triplets.push((i + 5, i, v));
        }
    }
    let graded = CscMat::from_triplets(gn, gn, &g_triplets).unwrap();
    let graded_chol = SparseCholesky::factor(&graded).unwrap();
    let x_true_g: Vec<f64> = (0..gn)
        .map(|i| (((i * 3 + 2) % 9) as f64 - 4.0) / d_scale[i])
        .collect();
    let b_g = spmv_csc(graded.as_view(), &x_true_g).unwrap();
    let x_g = graded_chol.solve(&b_g).unwrap();
    for i in 0..gn {
        let rel = (x_g[i] - x_true_g[i]).abs() / x_true_g[i].abs().max(1.0 / d_scale[i]);
        assert!(
            rel <= 1e-11,
            "1e12-graded sparse Cholesky mismatch at [{i}]: rel={rel:e}"
        );
    }
    // Verify SparseCholesky::solve_into ignores poisoned work and x buffers.
    for &byte in &POISON_BYTES {
        let pat = f64::from_bits(u64::from_ne_bytes([byte; 8]));
        let mut x_into = vec![pat; gn];
        let mut work = vec![pat; gn];
        graded_chol
            .solve_into(&b_g, &mut x_into, &mut work)
            .unwrap();
        assert_eq!(
            x_into.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x_g.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // 3. Disconnected multi-component SPD + isolated 1x1 + explicit stored 0.0 off-diagonals.
    //    Components: [0] (1x1), [1..3] (2x2), [3..9] (6x6 tridiag), [9] (1x1), [10..20] (10x10).
    let dn = 20;
    let mut d_trip = vec![
        (0, 0, 7.0),
        (1, 1, 4.0),
        (2, 1, -1.5),
        (1, 2, -1.5),
        (2, 2, 5.0),
        (9, 9, 0.25),
    ];
    for i in 3..9 {
        d_trip.push((i, i, 4.5));
        if i + 1 < 9 {
            d_trip.push((i + 1, i, -1.0));
            d_trip.push((i, i + 1, -1.0));
        }
    }
    for i in 10..20 {
        d_trip.push((i, i, 6.0));
        if i + 1 < 20 {
            d_trip.push((i + 1, i, -1.25));
            d_trip.push((i, i + 1, -1.25));
        }
        if i + 3 < 20 {
            // Explicit stored zero inside a component.
            d_trip.push((i + 3, i, 0.0));
            d_trip.push((i, i + 3, 0.0));
        }
    }
    let disc = CscMat::from_triplets(dn, dn, &d_trip).unwrap();
    let disc_chol = SparseCholesky::factor(&disc).unwrap();
    let x_true_d: Vec<f64> = (0..dn).map(|i| (i as f64 + 1.0) * 0.5 - 4.0).collect();
    let b_d = spmv_csc(disc.as_view(), &x_true_d).unwrap();
    let x_d = disc_chol.solve(&b_d).unwrap();
    assert_vec_close(&x_d, &x_true_d, 1e-12, "disconnected SPD solve");
    // Check isolated 1x1 components exactly.
    assert!((x_d[0] - x_true_d[0]).abs() <= 1e-15);
    assert!((x_d[9] - x_true_d[9]).abs() <= 1e-15);
}

#[test]
fn sparse_cholesky_upper_triangle_hygiene_and_banded_padding_nan() {
    // 1. SparseCholesky: CscView rejects non-finite upper entries, while arbitrary finite
    //    asymmetric/huge values in the strict upper triangle are completely ignored.
    assert!(matches!(
        CscView::new(2, 2, &[0, 1, 3], &[0, 0, 1], &[4.0, f64::NAN, 5.0]),
        Err(Error::NonFiniteInput { .. })
    ));

    let n = 8;
    let mut lower_only = Vec::new();
    let mut with_upper_garbage = Vec::new();
    for j in 0..n {
        let diag = 6.0 + j as f64 * 0.5;
        lower_only.push((j, j, diag));
        with_upper_garbage.push((j, j, diag));
        if j + 1 < n {
            lower_only.push((j + 1, j, -1.25));
            with_upper_garbage.push((j + 1, j, -1.25));
            // Asymmetric extreme finite garbage in strict upper triangle (row < col)
            with_upper_garbage.push((j, j + 1, 1.0e150));
        }
        if j + 3 < n {
            lower_only.push((j + 3, j, 0.3));
            with_upper_garbage.push((j + 3, j, 0.3));
            with_upper_garbage.push((j, j + 3, -f64::MAX * 0.25));
        }
    }
    let a_lower = CscMat::from_triplets(n, n, &lower_only).unwrap();
    let a_garbage = CscMat::from_triplets(n, n, &with_upper_garbage).unwrap();
    let f_lower = SparseCholesky::factor(&a_lower).unwrap();
    let f_garbage = SparseCholesky::factor_view(a_garbage.as_view()).unwrap();
    assert_eq!(f_garbage.perm(), f_lower.perm());
    assert_eq!(f_garbage.nnz_l(), f_lower.nnz_l());
    assert_eq!(f_garbage.log_det().to_bits(), f_lower.log_det().to_bits());
    let rhs: Vec<f64> = (0..n).map(|i| (i as f64) * 0.4 - 1.2).collect();
    assert_eq!(
        f_garbage
            .solve(&rhs)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        f_lower
            .solve(&rhs)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    // 2. BandedCholesky: trailing padding slots in padded bands (`len == n`) filled with
    //    `NaN` / `+Inf` / `-Inf` must be completely ignored for both bw=2 (penta) and bw=3.
    let bn = 16;
    let d0: Vec<f64> = (0..bn).map(|i| 8.0 + (i % 4) as f64 * 0.5).collect();
    let d1_compact: Vec<f64> = vec![-1.5; bn - 1];
    let d2_compact: Vec<f64> = vec![0.4; bn - 2];
    let d3_compact: Vec<f64> = vec![-0.15; bn - 3];

    let mut d1_padded = d1_compact.clone();
    d1_padded.push(f64::NAN);
    let mut d2_padded = d2_compact.clone();
    d2_padded.extend_from_slice(&[f64::INFINITY, f64::NEG_INFINITY]);
    let mut d3_padded = d3_compact.clone();
    d3_padded.extend_from_slice(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);

    let b_rhs: Vec<f64> = (0..bn).map(|i| (i as f64 + 1.0) * 0.25 - 2.0).collect();
    let mut ws = Workspace::new();

    for (compact, padded, label) in [
        (
            vec![d0.as_slice(), d1_compact.as_slice(), d2_compact.as_slice()],
            vec![d0.as_slice(), d1_padded.as_slice(), d2_padded.as_slice()],
            "penta bw=2",
        ),
        (
            vec![
                d0.as_slice(),
                d1_compact.as_slice(),
                d2_compact.as_slice(),
                d3_compact.as_slice(),
            ],
            vec![
                d0.as_slice(),
                d1_padded.as_slice(),
                d2_padded.as_slice(),
                d3_padded.as_slice(),
            ],
            "general bw=3",
        ),
    ] {
        let fc = BandedCholesky::factor(&compact).unwrap();
        let fp = BandedCholesky::factor(&padded).unwrap();
        assert_eq!(fp.log_det().to_bits(), fc.log_det().to_bits(), "{label}");
        for j in 0..bn {
            for k in 0..compact.len().min(bn - j) {
                assert_eq!(
                    fp.factor_entry(j + k, j).to_bits(),
                    fc.factor_entry(j + k, j).to_bits(),
                    "{label} L[{}, {j}]",
                    j + k
                );
            }
        }
        let mut xc = vec![0.0; bn];
        let mut xp = vec![f64::NAN; bn];
        fc.solve_into(&b_rhs, &mut xc).unwrap();
        fp.solve_into(&b_rhs, &mut xp).unwrap();
        assert_eq!(
            xp.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            xc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} solve_into"
        );

        let tr_c = banded_spd_trace_ainv_b_with_workspace(&fc, &compact, &mut ws).unwrap();
        let tr_p = banded_spd_trace_ainv_b_with_workspace(&fp, &padded, &mut ws).unwrap();
        assert_eq!(tr_p.to_bits(), tr_c.to_bits(), "{label} trace_ainv_b");
    }
}

fn poison_workspace(ws: &mut Workspace, min_bytes: usize, byte: u8) {
    let target = ws.capacity_bytes().max(min_bytes).max(1024);
    ws.preallocate(target).unwrap();
    let n_f64 = ws.capacity_bytes() / core::mem::size_of::<f64>();
    let pat = f64::from_bits(u64::from_ne_bytes([byte; 8]));
    {
        let (slice, _) = ws.scope().try_alloc::<f64>(n_f64).unwrap();
        slice.fill(pat);
    }
    ws.reset();
}

#[test]
fn pcg_edge_cases_exact_x0_indefinite_precond_max_iter_and_1x1_poison() {
    let mut ws = Workspace::new();

    // 1. Exact initial guess x0 = A^{-1} b converges in 0 iterations without modifying x0.
    let a = CscMat::from_triplets(
        3,
        3,
        &[
            (0, 0, 4.0),
            (1, 0, 1.0),
            (0, 1, 1.0),
            (1, 1, 5.0),
            (2, 1, -0.5),
            (1, 2, -0.5),
            (2, 2, 6.0),
        ],
    )
    .unwrap();
    let x0 = [1.5, -2.0, 0.25];
    let b = spmv_csc(a.as_view(), &x0).unwrap();
    let x0_bits = x0.map(f64::to_bits);

    let mut x = x0;
    let iters = solve_spd_cg_into(a.as_view(), &b, &mut x, 1e-12, 20, &mut ws).unwrap();
    assert_eq!(iters, 0);
    assert_eq!(x.map(f64::to_bits), x0_bits);

    let mut x_op = x0;
    let iters_op = solve_spd_cg_op_into(
        3,
        |v, out| spmv_csc_into(a.as_view(), v, out),
        |r, z| {
            z.copy_from_slice(r);
            Ok(())
        },
        &b,
        &mut x_op,
        1e-12,
        20,
        &mut ws,
    )
    .unwrap();
    assert_eq!(iters_op, 0);
    assert_eq!(x_op.map(f64::to_bits), x0_bits);

    // 2. Indefinite and singular matrix-free operators fail closed with NotPositiveDefinite.
    let mut x_indef = [0.0; 3];
    assert!(matches!(
        solve_spd_cg_op_unpreconditioned_into(
            3,
            |v, out| {
                out[0] = 2.0 * v[0];
                out[1] = -3.0 * v[1];
                out[2] = 4.0 * v[2];
                Ok(())
            },
            &[0.0, 1.0, 0.0],
            &mut x_indef,
            1e-12,
            10,
            &mut ws,
        ),
        Err(Error::NotPositiveDefinite { .. })
    ));

    let mut x_sing = [0.0; 3];
    assert!(matches!(
        solve_spd_cg_op_unpreconditioned_into(
            3,
            |v, out| {
                out[0] = 2.0 * v[0];
                out[1] = 0.0;
                out[2] = 4.0 * v[2];
                Ok(())
            },
            &[0.0, 1.0, 0.0],
            &mut x_sing,
            1e-12,
            10,
            &mut ws,
        ),
        Err(Error::NotPositiveDefinite { .. })
    ));

    // 3. Non-SPD and skew-symmetric (asymmetric) preconditioners fail closed.
    let mut x_neg_m = [0.0; 3];
    assert!(matches!(
        solve_spd_cg_op_into(
            3,
            |v, out| spmv_csc_into(a.as_view(), v, out),
            |r, z| {
                z[0] = r[0];
                z[1] = -2.0 * r[1];
                z[2] = r[2];
                Ok(())
            },
            &[0.0, 1.0, 0.0],
            &mut x_neg_m,
            1e-12,
            10,
            &mut ws,
        ),
        Err(Error::NotPositiveDefinite { .. })
    ));

    let mut x_skew_m = [0.0; 2];
    assert!(matches!(
        solve_spd_cg_op_into(
            2,
            |v, out| {
                out[0] = 3.0 * v[0];
                out[1] = 4.0 * v[1];
                Ok(())
            },
            |r, z| {
                // Skew-symmetric M^{-1}: r^T M^{-1} r == 0 for every nonzero r.
                z[0] = r[1];
                z[1] = -r[0];
                Ok(())
            },
            &[1.0, 2.0],
            &mut x_skew_m,
            1e-12,
            10,
            &mut ws,
        ),
        Err(Error::NotPositiveDefinite { .. })
    ));

    // 4. Max-iterations ConvergenceFailure on an ill-conditioned 20x20 SPD system.
    let cn = 20;
    let mut c_trip = Vec::new();
    for i in 0..cn {
        c_trip.push((i, i, 2.0 + 1e-4));
        if i + 1 < cn {
            c_trip.push((i + 1, i, -1.0));
            c_trip.push((i, i + 1, -1.0));
        }
    }
    let ill = CscMat::from_triplets(cn, cn, &c_trip).unwrap();
    let b_ill: Vec<f64> = (0..cn).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let mut x_ill = vec![0.0; cn];
    assert!(matches!(
        ill.solve_spd_cg_into(&b_ill, &mut x_ill, 1e-12, 2, &mut ws),
        Err(Error::ConvergenceFailure { iterations: 2, .. })
    ));
    x_ill.fill(0.0);
    assert!(matches!(
        solve_spd_cg_op_unpreconditioned_into(
            cn,
            |v, out| spmv_csc_into(ill.as_view(), v, out),
            &b_ill,
            &mut x_ill,
            1e-12,
            2,
            &mut ws,
        ),
        Err(Error::ConvergenceFailure { iterations: 2, .. })
    ));

    // 5. 1x1 system with [0x00, 0x3F, 0xFF] poisoned Workspace.
    let a1 = CscMat::from_triplets(1, 1, &[(0, 0, 4.0)]).unwrap();
    let min_bytes = pcg_workspace_bytes(1)
        .unwrap()
        .max(pcg_op_workspace_bytes(1).unwrap());
    let mut dirty_ws = Workspace::new();
    for &byte in &POISON_BYTES {
        poison_workspace(&mut dirty_ws, min_bytes, byte);
        let mut x1 = [0.0];
        let it1 = a1
            .solve_spd_cg_into(&[12.0], &mut x1, 1e-12, 5, &mut dirty_ws)
            .unwrap();
        assert_eq!(it1, 1);
        assert_eq!(x1[0].to_bits(), 3.0_f64.to_bits());

        poison_workspace(&mut dirty_ws, min_bytes, byte);
        let mut x1_op = [0.0];
        let it1_op = solve_spd_cg_op_into(
            1,
            |v, out| {
                out[0] = 4.0 * v[0];
                Ok(())
            },
            |r, z| {
                z[0] = 0.25 * r[0];
                Ok(())
            },
            &[12.0],
            &mut x1_op,
            1e-12,
            5,
            &mut dirty_ws,
        )
        .unwrap();
        assert_eq!(it1_op, 1);
        assert_eq!(x1_op[0].to_bits(), 3.0_f64.to_bits());
    }
}

#[test]
fn spmm_odd_widths_strided_layouts_nonfinite_and_extreme_scales() {
    use linearspan_core::MatRef;

    // Sparse CSR with empty row, hub row, and rebased slice_rows offset.
    let indptr = vec![0, 3, 3, 8, 9, 13, 15];
    let indices: Vec<u32> = vec![0, 2, 5, 0, 1, 2, 3, 4, 3, 1, 2, 4, 5, 0, 5];
    let eps = f64::EPSILON;
    let vals_f64 = vec![
        -1.0,
        1.0 + eps,
        0.5,
        2.0,
        -0.75,
        1.25,
        -3.5,
        0.25,
        f64::from_bits(1),
        -1.5,
        2.5,
        -0.125,
        4.0,
        0.75,
        -2.0,
    ];
    let vals_f32: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();
    let csr_f64 = CsrMat::new(6, 6, indptr.clone(), indices.clone(), vals_f64).unwrap();
    let csr_f32 = CsrMat::new(6, 6, indptr, indices, vals_f32).unwrap();
    let sub_f64 = csr_f64.slice_rows(1..6).unwrap();
    let sub_f32 = csr_f32.slice_rows(1..6).unwrap();
    assert!(sub_f64.base_offset() > 0);

    let sentinel = f64::from_bits(SENTINEL_BITS);

    for k in [1_usize, 3, 7, 8, 9, 15, 16, 17, 24, 33] {
        let m_full = csr_f64.nrows();
        let n = csr_f64.ncols();
        let b_rm: Vec<f64> = (0..n * k)
            .map(|idx| match idx % 7 {
                0 => 1.0,
                1 => 1.0 - eps,
                2 => -1.0,
                _ => ((idx * 13 + 5) % 23) as f64 * 0.125 - 1.25,
            })
            .collect();

        // Exact bitwise sequential-FMA reference for full f64 CSR.
        let mut want_full_f64 = vec![0.0_f64; m_full * k];
        for i in 0..m_full {
            let (cols, vals) = csr_f64.row_entries(i).unwrap();
            for j in 0..k {
                want_full_f64[i * k + j] = cols
                    .iter()
                    .zip(vals)
                    .fold(0.0, |s, (&c, &v)| v.mul_add(b_rm[c as usize * k + j], s));
            }
        }

        // Packed flat spmm_csr_into (f64 and f32) with pre-salted NaN output.
        let mut out_rm = vec![f64::NAN; m_full * k];
        spmm_csr_into(csr_f64.as_view(), &b_rm, k, &mut out_rm).unwrap();
        for (idx, (&g, &w)) in out_rm.iter().zip(&want_full_f64).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "packed f64 K={k} idx={idx}");
        }

        let mut want_full_f32 = vec![0.0_f64; m_full * k];
        for i in 0..m_full {
            let (cols, vals) = csr_f32.row_entries(i).unwrap();
            for j in 0..k {
                want_full_f32[i * k + j] = cols.iter().zip(vals).fold(0.0, |s, (&c, &v)| {
                    f64::from(v).mul_add(b_rm[c as usize * k + j], s)
                });
            }
        }
        out_rm.fill(f64::NEG_INFINITY);
        spmm_csr_into(csr_f32.as_view(), &b_rm, k, &mut out_rm).unwrap();
        for (idx, (&g, &w)) in out_rm.iter().zip(&want_full_f32).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "packed f32 K={k} idx={idx}");
        }

        // Rebased slice_rows across all 4 hoisted (B_UNIT_COL, OUT_UNIT_COL) layout combinations.
        let m_sub = sub_f64.nrows();
        let want_sub_f64 = &want_full_f64[k..];
        let want_sub_f32 = &want_full_f32[k..];

        let b_layouts = [
            (k, 1_usize),   // packed row-major
            (k + 3, 1),     // padded row-major (B_UNIT_COL = true)
            (1, n + 2),     // padded col-major (B_UNIT_COL = false)
            (2 * k + 5, 2), // general strided (B_UNIT_COL = false)
        ];
        let out_layouts = [
            (k, 1_usize),   // packed row-major
            (k + 4, 1),     // padded row-major (OUT_UNIT_COL = true)
            (1, m_sub + 2), // padded col-major (OUT_UNIT_COL = false)
            (2 * k + 3, 2), // general strided (OUT_UNIT_COL = false)
        ];

        for (brs, bcs) in b_layouts {
            let b_len = (n - 1) * brs + (k - 1) * bcs + 1;
            let mut b_buf = vec![f64::NAN; b_len];
            for r in 0..n {
                for c in 0..k {
                    b_buf[r * brs + c * bcs] = b_rm[r * k + c];
                }
            }
            let b_view = MatRef::from_strided_slice(&b_buf, n, k, brs, bcs).unwrap();

            for (ors, ocs) in out_layouts {
                let o_len = (m_sub - 1) * ors + (k - 1) * ocs + 1;
                let mut o_buf = vec![sentinel; o_len + 2];
                for r in 0..m_sub {
                    for c in 0..k {
                        o_buf[1 + r * ors + c * ocs] = f64::NAN;
                    }
                }
                {
                    let o_view =
                        MatMut::from_strided_slice_mut(&mut o_buf[1..=o_len], m_sub, k, ors, ocs)
                            .unwrap();
                    spmm_csr_view_into(sub_f64, b_view, o_view).unwrap();
                }
                let mut expected_buf = vec![sentinel; o_len + 2];
                for r in 0..m_sub {
                    for c in 0..k {
                        expected_buf[1 + r * ors + c * ocs] = want_sub_f64[r * k + c];
                    }
                }
                for (pos, (&g, &w)) in o_buf.iter().zip(&expected_buf).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "strided f64 K={k} B=({brs},{bcs}) O=({ors},{ocs}) pos={pos}"
                    );
                }

                // Also verify f32 CSR on the same strided combination.
                for r in 0..m_sub {
                    for c in 0..k {
                        o_buf[1 + r * ors + c * ocs] = f64::INFINITY;
                    }
                }
                {
                    let o_view =
                        MatMut::from_strided_slice_mut(&mut o_buf[1..=o_len], m_sub, k, ors, ocs)
                            .unwrap();
                    spmm_csr_view_into(sub_f32, b_view, o_view).unwrap();
                }
                for r in 0..m_sub {
                    for c in 0..k {
                        expected_buf[1 + r * ors + c * ocs] = want_sub_f32[r * k + c];
                    }
                }
                for (pos, (&g, &w)) in o_buf.iter().zip(&expected_buf).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "strided f32 K={k} B=({brs},{bcs}) O=({ors},{ocs}) pos={pos}"
                    );
                }
            }
        }
    }

    // Fail-closed non-finite checks in A, x (at chunk/tail offsets & empty columns), and B,
    // leaving output buffers completely untouched.
    for bad in SALTS {
        assert!(matches!(
            CsrView::new(2, 2, &[0, 1, 2], &[0, 1], &[1.0_f64, bad]),
            Err(Error::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            CscView::new(2, 2, &[0, 1, 2], &[0, 1], &[bad, 1.0_f64]),
            Err(Error::NonFiniteInput { index: 0, .. })
        ));
    }

    // 19-column CSR where column 17 is empty so a NaN at x[17] is never touched by gather.
    let sparse_19 = CsrMat::new(
        3,
        19,
        vec![0, 2, 2, 4],
        vec![0, 5, 2, 18],
        vec![1.0_f64, -2.0, 3.0, 0.5],
    )
    .unwrap();
    for bad_idx in [0_usize, 7, 8, 15, 16, 17, 18] {
        for bad in SALTS {
            let mut x = vec![1.0_f64; 19];
            x[bad_idx] = bad;
            let mut y = [42.0_f64; 3];
            assert!(matches!(
                spmv_csr_into(sparse_19.as_view(), &x, &mut y),
                Err(Error::NonFiniteInput { index, .. }) if index == bad_idx
            ));
            assert_eq!(y, [42.0; 3]);
        }
    }

    // Non-finite B in spmm_csr_into (at chunk/tail offsets) leaves out untouched.
    let k_bad = 17;
    for bad_idx in [0_usize, 7, 8, 15, 16, 19 * k_bad - 1] {
        for bad in SALTS {
            let mut b = vec![1.0_f64; 19 * k_bad];
            b[bad_idx] = bad;
            let mut out = vec![99.0_f64; 3 * k_bad];
            assert!(matches!(
                spmm_csr_into(sparse_19.as_view(), &b, k_bad, &mut out),
                Err(Error::NonFiniteInput { index, .. }) if index == bad_idx
            ));
            assert!(out.iter().all(|&v| v == 99.0));
        }
    }

    // Arithmetic overflow detected by fused `v - v` tracking across all strip widths (0, 7, 15, 16).
    let huge_csr = CsrMat::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![f64::MAX, 1.0]).unwrap();
    let mut y_ov = [0.0_f64; 2];
    assert!(matches!(
        spmv_csr_into(huge_csr.as_view(), &[2.0, 1.0], &mut y_ov),
        Err(Error::NumericalInstability { .. })
    ));
    for ov_col in [0_usize, 7, 15, 16] {
        let mut b = vec![1.0_f64; 2 * 17];
        b[ov_col] = 2.0;
        let mut out = vec![0.0_f64; 2 * 17];
        assert!(matches!(
            spmm_csr_into(huge_csr.as_view(), &b, 17, &mut out),
            Err(Error::NumericalInstability { .. })
        ));
    }

    // Extreme finite scales (subnormal, 1e-300, 1e300) pass without false positives.
    let tiny_sub = f64::from_bits(1);
    for scale in [tiny_sub, 1e-300, 1e300] {
        let a_ext = CsrMat::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0_f64, 1.0]).unwrap();
        let x_ext = [scale, -scale];
        let mut y_ext = [f64::NAN; 2];
        spmv_csr_into(a_ext.as_view(), &x_ext, &mut y_ext).unwrap();
        assert_eq!(y_ext[0].to_bits(), scale.to_bits());
        assert_eq!(y_ext[1].to_bits(), (-scale).to_bits());

        let b_ext: Vec<f64> = (0..2 * 17)
            .map(|idx| if idx % 2 == 0 { scale } else { -scale })
            .collect();
        let mut out_ext = vec![f64::NAN; 2 * 17];
        spmm_csr_into(a_ext.as_view(), &b_ext, 17, &mut out_ext).unwrap();
        for (&g, &w) in out_ext.iter().zip(&b_ext) {
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }
}
