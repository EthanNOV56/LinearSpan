//! Direct and iterative grid solves, plus specialized bandwidth-two comparisons.
//! All reference checks run on the timed inputs, outside the sample loop.
#![allow(
    clippy::print_stdout,
    reason = "Print untimed grid diagnostics in the CLI report"
)]

use std::hint::black_box;

use faer::{Side, linalg::solvers::Solve};
use linearspan::{
    BandedCholesky, SparseCholesky, Workspace, amd_order_csc,
    banded_spd_trace_ainv_b_with_workspace, solve_spd_cg_into,
};

use crate::{
    bench::{Baseline, Table},
    data::{
        build_grid_laplacian_2d, build_hp_filter_bands, build_hp_filter_faer_sparse,
        col_to_faer_mat, gen_col,
    },
    grid_reference as grid,
    hp_reference::{PentaLdl, check_solution},
    timing::{measure, pair},
};

pub(crate) fn run(table: Table) -> Result<(), String> {
    table.header("Regime 4: Sparse and banded SPD (sequential)");
    faer::set_global_parallelism(faer::Par::Seq);
    hp(table)?;
    grid_system(table)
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
