//! Direct and iterative grid solves, plus specialized bandwidth-two comparisons.
//! All reference checks run on the timed inputs, outside the sample loop.
#![allow(
    clippy::print_stdout,
    reason = "Print untimed grid diagnostics in the CLI report"
)]

use std::hint::black_box;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::lu::{NumericLu, factorize_symbolic_lu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Side, linalg::solvers::Solve};
use linearspan::{
    BandedCholesky, CscMat, CscView, SparseCholesky, SparseLu, SymbolicSparseLu, Workspace,
    amd_order_csc, banded_spd_trace_ainv_b_with_workspace, l2_norm, solve_spd_cg_into, spmv_csc,
    spmv_t_csc_into,
};

use crate::{
    bench::{Baseline, Table},
    data::{
        Rng, build_grid_laplacian_2d, build_hp_filter_bands, build_hp_filter_faer_sparse,
        col_to_faer_mat, gen_col, rel_vec_diff,
    },
    grid_reference as grid,
    hp_reference::{PentaLdl, check_solution},
    timing::{measure, pair},
};

pub(crate) fn run(table: Table) -> Result<(), String> {
    table.header("Regime 4: Sparse and banded SPD + nonsymmetric SparseLu (sequential)");
    faer::set_global_parallelism(faer::Par::Seq);
    hp(table)?;
    grid_system(table)?;
    directed_knn_sparse_lu(table)
}

fn column(x: &faer::Mat<f64>) -> Result<Vec<f64>, String> {
    if x.ncols() != 1 {
        return Err("expected single RHS".into());
    }
    Ok((0..x.nrows()).map(|i| x[(i, 0)]).collect())
}

fn hp(table: Table) -> Result<(), String> {
    let n = 100_000;
    let lambda = 1_600.;
    let (d, e, f) = build_hp_filter_bands(n, lambda);
    let bands: [&[f64]; 3] = [&d, &e, &f];
    let rhs = gen_col(n, 900);
    let b = rhs.as_slice();
    let owned = || {
        BandedCholesky::factor(&bands)
            .and_then(|factor| factor.solve(b))
            .map_err(|e| e.to_string())
    };
    let reference = || PentaLdl::factor(bands)?.solve(b);
    check_solution(bands, b, &owned()?)?;
    check_solution(bands, b, &reference()?)?;
    let (ls, other) = pair(
        1,
        8,
        1,
        || {
            black_box(owned()?);
            Ok(())
        },
        || {
            black_box(reference()?);
            Ok(())
        },
    )?;
    table.comparison(
        "HP n=100k b=2 BandedChol+solve",
        ls,
        other,
        None,
        Baseline::PentaLdl,
    );

    // A general sparse factorization is a separate observation, never
    // the denominator for the bandwidth-two pair.
    let bf = col_to_faer_mat(b);
    let af = build_hp_filter_faer_sparse(n, lambda)?;
    let csc = || {
        af.sp_cholesky(Side::Lower)
            .map(|f| f.solve(&bf))
            .map_err(|e| format!("{e:?}"))
    };
    check_solution(bands, b, &column(&csc()?)?)?;
    let observed = measure(1, 7, 1, || {
        black_box(csc()?);
        Ok(())
    })?;
    table.faer_only("HP n=100k CSC SparseChol+solve", observed);

    let bc = BandedCholesky::factor(&bands).map_err(|e| e.to_string())?;
    let ldl = PentaLdl::factor(bands)?;
    let mut x = vec![0.; n];
    let mut y = vec![0.; n];
    let (ls, other) = pair(
        1,
        8,
        1,
        || {
            bc.solve_into(b, &mut x).map_err(|e| e.to_string())?;
            black_box(&x);
            Ok(())
        },
        || {
            ldl.solve_into(b, &mut y)?;
            black_box(&y);
            Ok(())
        },
    )?;
    check_solution(bands, b, &x)?;
    check_solution(bands, b, &y)?;
    table.comparison(
        "HP n=100k b=2 solve (reuse)",
        ls,
        other,
        None,
        Baseline::PentaLdl,
    );

    let mut ws = Workspace::new();
    let diag = vec![1.; n];
    for (case, a1, a2) in [("A^-1", 0., 0.), ("A^-1 B", 0.25, -0.125)] {
        let sub1 = vec![a1; n - 1];
        let sub2 = vec![a2; n - 2];
        let target: [&[f64]; 3] = [&diag, &sub1, &sub2];
        let (mut tx, mut ty) = (0., 0.);
        let (ls, other) = pair(
            1,
            8,
            1,
            || {
                tx = black_box(
                    banded_spd_trace_ainv_b_with_workspace(&bc, &target, &mut ws)
                        .map_err(|e| e.to_string())?,
                );
                Ok(())
            },
            || {
                ty = black_box(ldl.trace(target)?);
                Ok(())
            },
        )?;
        if !tx.is_finite() || !ty.is_finite() || (tx - ty).abs() > 1e-11 * ty.abs() {
            return Err(format!("HP trace({case}) differs {tx:e} vs {ty:e}"));
        }
        table.comparison(
            &format!("HP n=100k b=2 Takahashi trace({case}) (reuse)"),
            ls,
            other,
            None,
            Baseline::PentaLdl,
        );
    }
    Ok(())
}

fn grid_system(table: Table) -> Result<(), String> {
    let (matrix, af) = build_grid_laplacian_2d(50, 0.01)?;
    let a = matrix.as_view();
    let n = a.ncols();
    let rhs = gen_col(n, 950);
    let b = rhs.as_slice();
    let bf = col_to_faer_mat(b);

    let order = || amd_order_csc(a).map_err(|e| e.to_string());
    let ls = order()?;
    let strict = ls
        .estimated_lnz()
        .checked_sub(n)
        .ok_or("invalid grid diagonal count")?;
    let natural = grid::check_fill(a, ls.perm(), ls.inv_perm(), strict)?;
    let (perm, inv, reference_strict) = grid::amd_with_fill(a)?;
    if grid::check_fill(a, &perm, &inv, reference_strict)? != natural {
        return Err("inconsistent natural grid fill".into());
    }
    let (ls, other) = pair(
        1,
        8,
        1,
        || {
            black_box(order()?);
            Ok(())
        },
        || {
            black_box(grid::amd_with_fill(a)?);
            Ok(())
        },
    )?;
    table.comparison(
        "2D Grid 50x50 AMD order + strict fill",
        ls,
        other,
        None,
        Baseline::Amd,
    );

    let factor = || SparseCholesky::factor(&matrix).map_err(|e| e.to_string());
    let reference = || af.sp_cholesky(Side::Lower).map_err(|e| format!("{e:?}"));
    let chol = factor()?;
    let chol_f = reference()?;
    grid::check_residual(a, b, &chol.solve(b).map_err(|e| e.to_string())?, 1e-12)?;
    grid::check_residual(a, b, &column(&chol_f.solve(&bf))?, 1e-12)?;
    let (ls, other) = pair(
        1,
        8,
        1,
        || {
            black_box(factor()?.solve(b).map_err(|e| e.to_string())?);
            Ok(())
        },
        || {
            black_box(reference()?.solve(&bf));
            Ok(())
        },
    )?;
    table.row("2D Grid 50x50 SparseChol+solve", ls, other, None);

    let mut x = vec![0.; n];
    let mut work = vec![0.; n];
    let mut xf = bf.clone();
    let (ls, other) = pair(
        2,
        10,
        20,
        || {
            chol.solve_into(b, &mut x, &mut work)
                .map_err(|e| e.to_string())?;
            black_box(&x);
            Ok(())
        },
        || {
            xf.copy_from(&bf);
            chol_f.solve_in_place(&mut xf);
            black_box(&xf);
            Ok(())
        },
    )?;
    grid::check_residual(a, b, &x, 1e-12)?;
    grid::check_residual(a, b, &column(&xf)?, 1e-12)?;
    table.row("2D Grid 50x50 SparseChol solve only", ls, other, None);

    let mut scratch = Workspace::new();
    let mut pcg = grid::Pcg::new(n);
    let mut y = vec![0.; n];
    let (mut x_it, mut y_it) = (0, 0);
    let (ls, other) = pair(
        1,
        8,
        1,
        || {
            x.fill(0.);
            x_it = solve_spd_cg_into(a, b, &mut x, 1e-10, 2_000, &mut scratch)
                .map_err(|e| e.to_string())?;
            black_box(&x);
            Ok(())
        },
        || {
            y.fill(0.);
            y_it = pcg.solve(a, b, &mut y, 1e-10, 2_000)?;
            black_box(&y);
            Ok(())
        },
    )?;
    let rx = grid::check_residual(a, b, &x, 1e-10)?;
    let ry = grid::check_residual(a, b, &y, 1e-10)?;
    table.comparison(
        "2D Grid 50x50 Jacobi-PCG",
        ls,
        other,
        None,
        Baseline::GridPcg,
    );
    if table.tsv_suite.is_none() {
        println!(
            "  Grid strict fill, LinearSpan {strict}, AMD {reference_strict}, natural {natural}"
        );
        println!(
            "  PCG iterations and relative residual, LinearSpan {x_it} {rx:e}, reference {y_it} {ry:e}"
        );
    }
    Ok(())
}

/// Build an asymmetric, row-standardized directed $k$-NN matrix $A = I - \rho W$ on a
/// perturbed 2D lattice in both LinearSpan `CscMat` and `faer::sparse::SparseColMat<usize, f64>`
/// from identical triplets.
///
/// For all $\rho \neq 0$, the CSC sparsity pattern depends only on `(n, k_neighbors, seed)`.
/// Every row of $W$ has positive inverse-distance weights summing to `1.0`, so $A$ is strictly
/// diagonally dominant for $|\rho| < 1$ and rank-deficient (`(I - W) 1 == 0`) at $\rho = 1.0$.
pub(crate) fn build_directed_knn_i_minus_rho_w(
    n: usize,
    k_neighbors: usize,
    rho: f64,
    seed: u64,
) -> Result<(CscMat, SparseColMat<usize, f64>), String> {
    if n < 2 || k_neighbors == 0 || k_neighbors >= n {
        return Err(format!(
            "invalid directed k-NN parameters: n={n}, k={k_neighbors}"
        ));
    }
    let gx = (n as f64).sqrt().ceil() as usize;
    let gy = n.div_ceil(gx);
    let mut rng = Rng::new(seed);
    let mut coords = Vec::with_capacity(n);
    for idx in 0..n {
        let r = idx / gx;
        let c = idx % gx;
        // Asymmetric jitter breaks lattice ties and makes the directed k-NN adjacency
        // structurally and numerically asymmetric.
        let x = c as f64 + 0.42 * rng.next_sym();
        let y = r as f64 + 0.42 * rng.next_sym();
        coords.push((x, y));
    }

    let radius: isize = if k_neighbors <= 8 { 2 } else { 3 };
    let mut ls_triplets = Vec::with_capacity(n * (k_neighbors + 1));
    let mut faer_triplets = Vec::with_capacity(n * (k_neighbors + 1));
    let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(49);

    for i in 0..n {
        let (xi, yi) = coords[i];
        candidates.clear();
        if n <= 32 {
            for (j, &(xj, yj)) in coords.iter().enumerate() {
                if j != i {
                    let dx = xi - xj;
                    let dy = yi - yj;
                    candidates.push((dx * dx + dy * dy, j));
                }
            }
        } else {
            let ri = (i / gx) as isize;
            let ci = (i % gx) as isize;
            let r_lo = (ri - radius).max(0) as usize;
            let r_hi = (ri + radius).min((gy - 1) as isize) as usize;
            let c_lo = (ci - radius).max(0) as usize;
            let c_hi = (ci + radius).min((gx - 1) as isize) as usize;
            for r in r_lo..=r_hi {
                for c in c_lo..=c_hi {
                    let j = r * gx + c;
                    if j < n && j != i {
                        let (xj, yj) = coords[j];
                        let dx = xi - xj;
                        let dy = yi - yj;
                        candidates.push((dx * dx + dy * dy, j));
                    }
                }
            }
        }
        if candidates.len() < k_neighbors {
            candidates.clear();
            for (j, &(xj, yj)) in coords.iter().enumerate() {
                if j != i {
                    let dx = xi - xj;
                    let dy = yi - yj;
                    candidates.push((dx * dx + dy * dy, j));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        candidates.truncate(k_neighbors);

        let mut raw_sum = 0.0_f64;
        for &(d2, _) in &candidates {
            raw_sum += 1.0 / (0.15 + d2.sqrt());
        }
        let mut w_acc = 0.0_f64;
        ls_triplets.push((i, i, 1.0));
        faer_triplets.push(Triplet::new(i, i, 1.0));
        for (pos, &(d2, j)) in candidates.iter().enumerate() {
            let w = if pos + 1 == candidates.len() {
                1.0 - w_acc
            } else {
                let wj = (1.0 / (0.15 + d2.sqrt())) / raw_sum;
                w_acc += wj;
                wj
            };
            let val = -rho * w;
            ls_triplets.push((i, j, val));
            faer_triplets.push(Triplet::new(i, j, val));
        }
    }

    let ls_mat = CscMat::from_triplets(n, n, &ls_triplets)
        .map_err(|e| format!("directed k-NN CscMat failed: {e}"))?;
    let faer_mat = SparseColMat::try_new_from_triplets(n, n, &faer_triplets)
        .map_err(|e| format!("directed k-NN faer SparseColMat failed: {e:?}"))?;
    Ok((ls_mat, faer_mat))
}

fn check_nonsym_residual(
    a: CscView<'_, f64>,
    x: &[f64],
    b: &[f64],
    tol: f64,
) -> Result<(), String> {
    let ax = spmv_csc(a, x).map_err(|e| format!("spmv_csc: {e}"))?;
    let diff: Vec<f64> = ax.iter().zip(b).map(|(u, v)| u - v).collect();
    let rel = l2_norm(&diff) / l2_norm(b).max(1e-300);
    if !rel.is_finite() || rel > tol {
        return Err(format!("nonsymmetric residual {rel:.3e} > tol {tol:.0e}"));
    }
    Ok(())
}

fn check_nonsym_transpose_residual(
    a: CscView<'_, f64>,
    x: &[f64],
    b: &[f64],
    tol: f64,
) -> Result<(), String> {
    let mut atx = vec![0.0_f64; a.ncols()];
    spmv_t_csc_into(a, x, &mut atx).map_err(|e| format!("spmv_t_csc_into: {e}"))?;
    let diff: Vec<f64> = atx.iter().zip(b).map(|(u, v)| u - v).collect();
    let rel = l2_norm(&diff) / l2_norm(b).max(1e-300);
    if !rel.is_finite() || rel > tol {
        return Err(format!(
            "nonsymmetric transpose residual {rel:.3e} > tol {tol:.0e}"
        ));
    }
    Ok(())
}

fn directed_knn_sparse_lu(table: Table) -> Result<(), String> {
    for &(n, seed, fac_samples, solve_inner) in &[
        (2_000_usize, 9701_u64, 8_usize, 10_usize),
        (10_000, 9801, 6, 4),
    ] {
        let (a0, a0_f) = build_directed_knn_i_minus_rho_w(n, 5, 0.45, seed)?;
        let (a1, a1_f) = build_directed_knn_i_minus_rho_w(n, 5, 0.75, seed)?;
        let rhs = gen_col(n, seed + 1);
        let rhs_t = gen_col(n, seed + 2);
        let b = rhs.as_slice();
        let bt = rhs_t.as_slice();
        let bf = col_to_faer_mat(b);
        let btf = col_to_faer_mat(bt);

        // 1. Cold factorization: SparseLu::factor vs faer::sparse sp_lu().
        let lu_cold = SparseLu::factor(&a1).map_err(|e| e.to_string())?;
        let lu_f_cold = a1_f.sp_lu().map_err(|e| format!("faer sp_lu: {e:?}"))?;
        let x_cold = lu_cold.solve(b).map_err(|e| e.to_string())?;
        let x_f_cold = column(&lu_f_cold.solve(&bf))?;
        check_nonsym_residual(a1.as_view(), &x_cold, b, 1e-12)?;
        check_nonsym_residual(a1.as_view(), &x_f_cold, b, 1e-12)?;
        let agree_cold = rel_vec_diff(&x_cold, &x_f_cold);
        if !agree_cold.is_finite() || agree_cold > 1e-12 {
            return Err(format!(
                "SparseLu N={n} cold solve disagreement vs faer: {agree_cold:.3e}"
            ));
        }

        let (ls_cold, f_cold) = pair(
            1,
            fac_samples,
            1,
            || {
                let f = SparseLu::factor(black_box(&a1)).map_err(|e| e.to_string())?;
                black_box((f.log_abs_det(), f.det_sign()));
                Ok(())
            },
            || {
                let f = black_box(&a1_f).sp_lu().map_err(|e| format!("{e:?}"))?;
                black_box(f);
                Ok(())
            },
        )?;
        table.row(
            &format!("Directed k-NN N={n} SparseLu cold factor"),
            ls_cold,
            f_cold,
            None,
        );

        // 2. Fixed-pattern symbolic reuse: refactor_into + log_abs_det vs faer numeric LU.
        let sym = SymbolicSparseLu::analyze(&a0).map_err(|e| e.to_string())?;
        let ws_bytes = sym
            .factor_workspace_bytes()
            .map_err(|e| e.to_string())?
            .max(sym.solve_workspace_bytes().map_err(|e| e.to_string())?);
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(|e| e.to_string())?;
        let mut lu = SparseLu::factor_with_symbolic(&sym, a0.as_view(), 0.1, &mut ws)
            .map_err(|e| e.to_string())?;
        lu.refactor_into(a1.as_view(), 0.1, &mut ws)
            .map_err(|e| e.to_string())?;

        let sym_f = factorize_symbolic_lu(a0_f.symbolic(), Default::default())
            .map_err(|e| format!("faer symbolic lu: {e:?}"))?;
        let mut num_f = NumericLu::<usize, f64>::new();
        let mut factor_mem = MemBuffer::new(
            sym_f.factorize_numeric_lu_scratch::<f64>(faer::Par::Seq, Default::default()),
        );
        let mut solve_mem = MemBuffer::new(sym_f.solve_in_place_scratch::<f64>(1, faer::Par::Seq));
        let mut solve_t_mem =
            MemBuffer::new(sym_f.solve_transpose_in_place_scratch::<f64>(1, faer::Par::Seq));
        let _ = sym_f
            .factorize_numeric_lu(
                &mut num_f,
                a1_f.as_ref(),
                faer::Par::Seq,
                MemStack::new(&mut factor_mem),
                Default::default(),
            )
            .map_err(|e| format!("faer numeric lu warmup: {e:?}"))?;

        let mut last_log_det = 0.0_f64;
        let (ls_refac, f_refac) = pair(
            1,
            fac_samples,
            1,
            || {
                lu.refactor_into(black_box(a1.as_view()), 0.1, &mut ws)
                    .map_err(|e| e.to_string())?;
                last_log_det = black_box(lu.log_abs_det());
                black_box(lu.det_sign());
                Ok(())
            },
            || {
                let lu_ref = sym_f
                    .factorize_numeric_lu(
                        &mut num_f,
                        black_box(a1_f.as_ref()),
                        faer::Par::Seq,
                        MemStack::new(&mut factor_mem),
                        Default::default(),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                black_box(lu_ref);
                Ok(())
            },
        )?;
        // For row-stochastic W and |rho| < 1, Gershgorin/Perron-Frobenius implies det(I - rho W) > 0.
        if !last_log_det.is_finite() || lu.det_sign() != 1 {
            return Err(format!(
                "SparseLu N={n} invalid determinant: log_abs_det={last_log_det}, sign={}",
                lu.det_sign()
            ));
        }
        table.row(
            &format!("Directed k-NN N={n} SparseLu refactor+logdet"),
            ls_refac,
            f_refac,
            None,
        );

        // 3. Zero-allocation solve_into & solve_transpose_into vs faer LuRef with preallocated stack.
        let lu_f = sym_f
            .factorize_numeric_lu(
                &mut num_f,
                a1_f.as_ref(),
                faer::Par::Seq,
                MemStack::new(&mut factor_mem),
                Default::default(),
            )
            .map_err(|e| format!("faer numeric lu post-bench: {e:?}"))?;

        let mut x = vec![0.0_f64; n];
        let mut xf = bf.clone();
        let (ls_solve, f_solve) = pair(
            2,
            10,
            solve_inner,
            || {
                lu.solve_into(black_box(b), &mut x, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&x);
                Ok(())
            },
            || {
                xf.copy_from(&bf);
                lu_f.solve_in_place_with_conj(
                    faer::Conj::No,
                    xf.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut solve_mem),
                );
                black_box(&xf);
                Ok(())
            },
        )?;
        let xf_vec = column(&xf)?;
        check_nonsym_residual(a1.as_view(), &x, b, 1e-12)?;
        check_nonsym_residual(a1.as_view(), &xf_vec, b, 1e-12)?;
        let agree_solve = rel_vec_diff(&x, &xf_vec);
        if !agree_solve.is_finite() || agree_solve > 1e-12 {
            return Err(format!(
                "SparseLu N={n} solve_into disagreement vs faer: {agree_solve:.3e}"
            ));
        }
        table.row(
            &format!("Directed k-NN N={n} SparseLu solve_into"),
            ls_solve,
            f_solve,
            None,
        );

        let mut xt = vec![0.0_f64; n];
        let mut xtf = btf.clone();
        let (ls_solvet, f_solvet) = pair(
            2,
            10,
            solve_inner,
            || {
                lu.solve_transpose_into(black_box(bt), &mut xt, &mut ws)
                    .map_err(|e| e.to_string())?;
                black_box(&xt);
                Ok(())
            },
            || {
                xtf.copy_from(&btf);
                lu_f.solve_transpose_in_place_with_conj(
                    faer::Conj::No,
                    xtf.as_mut(),
                    faer::Par::Seq,
                    MemStack::new(&mut solve_t_mem),
                );
                black_box(&xtf);
                Ok(())
            },
        )?;
        let xtf_vec = column(&xtf)?;
        check_nonsym_transpose_residual(a1.as_view(), &xt, bt, 1e-12)?;
        check_nonsym_transpose_residual(a1.as_view(), &xtf_vec, bt, 1e-12)?;
        let agree_solvet = rel_vec_diff(&xt, &xtf_vec);
        if !agree_solvet.is_finite() || agree_solvet > 1e-12 {
            return Err(format!(
                "SparseLu N={n} solve_transpose_into disagreement vs faer: {agree_solvet:.3e}"
            ));
        }
        table.row(
            &format!("Directed k-NN N={n} SparseLu solve_t_into"),
            ls_solvet,
            f_solvet,
            None,
        );

        if table.tsv_suite.is_none() {
            println!(
                "  Directed k-NN N={n} SparseLu: nnz(A)={}, nnz(L)={}, nnz(U)={}, log|det|={:.6}",
                a1.nnz(),
                lu.nnz_l(),
                lu.nnz_u(),
                last_log_det,
            );
        }
    }
    Ok(())
}
