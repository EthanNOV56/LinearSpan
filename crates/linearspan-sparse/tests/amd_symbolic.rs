//! Check AMD's symbolic count by eliminating vertices directly in the original graph.

use linearspan_blas as _;
use linearspan_core::Error;
use linearspan_sparse::amd::{amd_order_csc_with_dense_factor, amd_order_with_dense_factor};
use linearspan_sparse::{
    AmdOrder, CscMat, CscView, amd_order, amd_order_csc, strict_lnz_for_order,
};

type Graph = Vec<Vec<bool>>;

fn graph(n: usize, edge: impl Fn(usize, usize) -> bool) -> Graph {
    let mut adj = vec![vec![false; n]; n];
    for j in 0..n {
        for i in 0..j {
            let linked = edge(i, j);
            adj[i][j] = linked;
            adj[j][i] = linked;
        }
    }
    adj
}

// A pivot contributes its diagonal and one entry for every remaining neighbor.
// Its Schur complement connects all pairs of those neighbors.
fn elimination_lnz(mut adj: Graph, perm: &[usize]) -> usize {
    let mut lnz = 0;
    for &pivot in perm {
        let neighbors: Vec<_> = adj[pivot]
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

#[allow(
    clippy::expect_used,
    reason = "generated graphs are valid CSC patterns"
)]
fn check(label: &str, adj: Graph) {
    let n = adj.len();
    let natural: Vec<_> = (0..n).collect();
    let mut first = None;
    for storage in ["lower", "upper", "full"] {
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        for (col, neighbors) in adj.iter().enumerate() {
            for (row, &linked) in neighbors.iter().enumerate() {
                let stored = match storage {
                    "lower" => linked && row > col,
                    "upper" => linked && row < col,
                    _ => linked || row == col,
                };
                if stored {
                    rows.push(row);
                }
            }
            ptr.push(rows.len());
        }

        let order = amd_order(n, &ptr, &rows).expect("valid graph");
        let values = vec![1.0; rows.len()];
        let view = CscView::new(n, n, &ptr, &rows, &values).expect("valid graph");
        assert_eq!(
            order,
            amd_order_csc(view).expect("valid CSC"),
            "{label} {storage}"
        );
        let perm = order.perm();
        assert_eq!(perm.len(), n, "{label} {storage}");
        assert_eq!(order.inv_perm().len(), n, "{label} {storage}");
        for (k, &vertex) in perm.iter().enumerate() {
            assert_eq!(
                order.inv_perm().get(vertex),
                Some(&k),
                "{label} {storage} pivot {k}, perm={perm:?}"
            );
        }
        assert_eq!(
            order.estimated_lnz(),
            elimination_lnz(adj.clone(), perm),
            "{label} {storage} perm={perm:?}"
        );
        for order in [perm, natural.as_slice(), order.inv_perm()] {
            assert_eq!(
                strict_lnz_for_order(n, &ptr, &rows, order).expect("valid order"),
                elimination_lnz(adj.clone(), order) - n,
                "{label} {storage} order={order:?}"
            );
        }
        if let Some(previous) = &first {
            assert_eq!(previous, &order, "{label} lower vs {storage}");
        } else {
            first = Some(order);
        }
    }
}

#[test]
fn all_labeled_simple_graphs_through_five_vertices() {
    // Includes dimension zero, isolated vertices, disconnected components and degree ties.
    for n in 0..=5 {
        let edge_count: usize = (0..n).sum();
        for mask in 0..(1_usize << edge_count) {
            let adj = graph(n, |i, j| mask & (1_usize << (j * (j - 1) / 2 + i)) != 0);
            check(&format!("n={n} mask={mask:#x}"), adj);
        }
    }
}

#[test]
fn hub_position_changes_fill() {
    let star = graph(6, |i, _| i == 0);
    assert_eq!(elimination_lnz(star.clone(), &[0, 1, 2, 3, 4, 5]), 21);
    assert_eq!(elimination_lnz(star.clone(), &[1, 2, 3, 4, 5, 0]), 11);
    check("star", star);
}

#[test]
fn structured_patterns() {
    check(
        "cycle with equal degrees",
        graph(32, |i, j| j == i + 1 || j - i == 31),
    );
    // Both hubs exceed the default dense threshold floor(10 * sqrt(128)) = 113.
    check(
        "two dense rows and a path",
        graph(128, |i, j| i < 2 || j == i + 1),
    );
    check("block arrow", graph(43, |i, j| i / 5 == j / 5 || j >= 40));
    // Saddle-point 2x2 block [A B^T; B 0] with tridiagonal A and overlapping off-diagonal B.
    check(
        "saddle-point 2x2 block",
        graph(36, |i, j| {
            if j < 24 {
                j == i + 1
            } else {
                i < 24 && (i / 2 == j - 24 || i % 12 == j - 24)
            }
        }),
    );
}

#[test]
fn directed_duplicates_and_inverse_order() {
    // Star edges 0-1 and 0-3 appear below the diagonal, 0-2 and 0-4
    // above, 0-5 on both sides. Include unsorted repeats and diagonals.
    let ptr = [0, 5, 5, 7, 7, 8, 10];
    let rows = [5, 3, 1, 0, 3, 0, 0, 0, 5, 0];
    let star = graph(6, |i, _| i == 0);
    let perm = [1, 2, 3, 4, 5, 0];
    let inverse = [5, 0, 1, 2, 3, 4];
    for (order, expected) in [(perm, 5), (inverse, 11), ([0, 1, 2, 3, 4, 5], 15)] {
        assert_eq!(elimination_lnz(star.clone(), &order) - 6, expected);
        assert_eq!(
            strict_lnz_for_order(6, &ptr, &rows, &order).unwrap(),
            expected
        );
    }
}

#[test]
fn fixed_order_rejects_malformed_inputs() {
    for result in [
        strict_lnz_for_order(2, &[0, 0, 0], &[], &[0]),
        strict_lnz_for_order(0, &[0], &[], &[0]),
        strict_lnz_for_order(2, &[0, 0], &[], &[0, 1]),
        strict_lnz_for_order(2, &[0, 0, 1], &[], &[0, 1]),
    ] {
        assert!(matches!(result, Err(Error::DimensionMismatch { .. })));
    }
    for result in [
        strict_lnz_for_order(2, &[0, 0, 0], &[], &[1, 1]),
        strict_lnz_for_order(2, &[0, 0, 0], &[], &[0, 2]),
        strict_lnz_for_order(2, &[0, 1, 0], &[], &[0, 1]),
        strict_lnz_for_order(2, &[1, 1, 1], &[0], &[0, 1]),
        strict_lnz_for_order(2, &[0, 1, 1], &[2], &[0, 1]),
        strict_lnz_for_order(usize::MAX, &[], &[], &[]),
    ] {
        assert!(matches!(result, Err(Error::InvalidInput { .. })));
    }
}

#[allow(
    clippy::expect_used,
    reason = "test helper verifies validated symmetric 2x2 block test cases"
)]
fn assert_symmetric_block_2x2_parity(
    label: &str,
    a_upper: &CscMat,
    b: &CscMat,
    c_upper: Option<&CscMat>,
) {
    let n = a_upper.nrows();
    let m = b.nrows();
    let dim = n + m;
    let c_view = c_upper.map(CscMat::as_view);

    let block = CscMat::from_symmetric_block_2x2_upper(a_upper.as_view(), b.as_view(), c_view)
        .expect("valid symmetric 2x2 block matrix");
    assert_eq!(block.nrows(), dim, "{label} nrows");
    assert_eq!(block.ncols(), dim, "{label} ncols");
    assert_eq!(
        block.nnz(),
        a_upper.nnz() + b.nnz() + c_upper.map_or(0, CscMat::nnz),
        "{label} nnz"
    );

    // Verify preserved numeric values in [[A_upper, B^T], [0, C_upper]].
    for row in 0..dim {
        for col in 0..dim {
            let expected = if row < n && col < n {
                a_upper.get(row, col)
            } else if row < n && col >= n {
                b.get(col - n, row)
            } else if row >= n && col >= n {
                c_upper.and_then(|c| c.get(row - n, col - n))
            } else {
                None
            };
            assert_eq!(
                block.get(row, col).map(f64::to_bits),
                expected.map(f64::to_bits),
                "{label} numeric mismatch at ({row}, {col})"
            );
        }
    }

    // Assemble the full symmetric matrix [[A, B^T], [B, C]] manually from triplets.
    let mut triplets = Vec::new();
    let mut adj = vec![vec![false; dim]; dim];
    for col in 0..n {
        if let Some((rows, vals)) = a_upper.col_entries(col) {
            for (&row, &val) in rows.iter().zip(vals.iter()) {
                triplets.push((row, col, val));
                if row < col {
                    triplets.push((col, row, val));
                    adj[row][col] = true;
                    adj[col][row] = true;
                }
            }
        }
    }
    for col in 0..n {
        if let Some((rows, vals)) = b.col_entries(col) {
            for (&row, &val) in rows.iter().zip(vals.iter()) {
                let shifted_row = n + row;
                triplets.push((col, shifted_row, val));
                triplets.push((shifted_row, col, val));
                adj[col][shifted_row] = true;
                adj[shifted_row][col] = true;
            }
        }
    }
    if let Some(c) = c_upper {
        for col in 0..m {
            if let Some((rows, vals)) = c.col_entries(col) {
                for (&row, &val) in rows.iter().zip(vals.iter()) {
                    let r = n + row;
                    let k = n + col;
                    triplets.push((r, k, val));
                    if row < col {
                        triplets.push((k, r, val));
                        adj[r][k] = true;
                        adj[k][r] = true;
                    }
                }
            }
        }
    }
    let manual_sym = CscMat::from_triplets(dim, dim, &triplets).expect("valid symmetric triplets");

    let order_block = amd_order_csc(block.as_view()).expect("amd_order_csc on 2x2 block");
    let order_sym = amd_order_csc(manual_sym.as_view()).expect("amd_order_csc on manual block");
    assert_eq!(order_block, order_sym, "{label} amd_order_csc parity");
    assert_eq!(
        order_block.estimated_lnz(),
        elimination_lnz(adj.clone(), order_block.perm()),
        "{label} exact elimination_lnz"
    );

    let natural: Vec<usize> = (0..dim).collect();
    let reversed: Vec<usize> = (0..dim).rev().collect();
    for perm in [
        order_block.perm(),
        order_block.inv_perm(),
        natural.as_slice(),
        reversed.as_slice(),
    ] {
        let lnz_block = strict_lnz_for_order(dim, block.col_ptr(), block.row_idx(), perm)
            .expect("strict_lnz_for_order on 2x2 block");
        let lnz_sym = strict_lnz_for_order(dim, manual_sym.col_ptr(), manual_sym.row_idx(), perm)
            .expect("strict_lnz_for_order on manual block");
        assert_eq!(lnz_block, lnz_sym, "{label} strict_lnz parity for {perm:?}");
        assert_eq!(
            lnz_block + dim,
            elimination_lnz(adj.clone(), perm),
            "{label} strict_lnz vs explicit elimination for {perm:?}"
        );
    }
    assert_eq!(
        strict_lnz_for_order(dim, block.col_ptr(), block.row_idx(), order_block.perm())
            .expect("strict_lnz on AMD perm")
            + dim,
        order_block.estimated_lnz(),
        "{label} strict_lnz + dim == estimated_lnz"
    );
}

#[test]
fn symmetric_block_2x2_upper_matches_manual_triplet_assembly_for_amd_and_strict_lnz() {
    // 1. Tridiagonal A (24x24) with overlapping sparse off-diagonal B (12x24),
    //    tested both as a saddle-point block (C = None) and regularized/coupled (C = Some).
    let mut a_triplets = Vec::new();
    for j in 0..24 {
        a_triplets.push((j, j, 2.0 + 0.1 * j as f64));
        if j > 0 {
            a_triplets.push((j - 1, j, -0.5));
        }
    }
    let mut b_triplets = Vec::new();
    for r in 0..12 {
        for c in 0..24 {
            if c / 2 == r || c % 12 == r {
                b_triplets.push((r, c, ((r + 1) as f64) - 0.25 * (c as f64)));
            }
        }
    }
    let mut c_triplets = Vec::new();
    for j in 0..12 {
        c_triplets.push((j, j, -1e-3 * (j + 1) as f64));
        if j >= 2 {
            c_triplets.push((j - 2, j, 0.125));
        }
    }
    let a_tri = CscMat::from_triplets(24, 24, &a_triplets).unwrap();
    let b_overlap = CscMat::from_triplets(12, 24, &b_triplets).unwrap();
    let c_reg = CscMat::from_triplets(12, 12, &c_triplets).unwrap();
    assert_symmetric_block_2x2_parity(
        "tridiagonal saddle-point (C = None)",
        &a_tri,
        &b_overlap,
        None,
    );
    assert_symmetric_block_2x2_parity(
        "tridiagonal coupled 2x2 (C = Some)",
        &a_tri,
        &b_overlap,
        Some(&c_reg),
    );

    // 2. Block-diagonal A (20x20) + dense row + sparse rows + empty row in B, with & without C.
    let mut a_block = Vec::new();
    for j in 0..20 {
        let block_start = (j / 4) * 4;
        for i in block_start..=j {
            a_block.push((i, j, if i == j { 4.0 } else { -0.25 }));
        }
    }
    let mut b_mixed = Vec::new();
    for c in 0..20 {
        b_mixed.push((0, c, 1.0));
        b_mixed.push((1 + (c % 5), c, -1.5));
    }
    // Row 6 of B intentionally left empty.
    let a_blk = CscMat::from_triplets(20, 20, &a_block).unwrap();
    let b_blk = CscMat::from_triplets(7, 20, &b_mixed).unwrap();
    let c_blk = CscMat::from_triplets(
        7,
        7,
        &[
            (0, 0, -2.0),
            (1, 3, 0.5),
            (3, 3, -1.0),
            (4, 6, -0.75),
            (6, 6, -0.5),
        ],
    )
    .unwrap();
    assert_symmetric_block_2x2_parity(
        "block-diagonal + dense row (C = None)",
        &a_blk,
        &b_blk,
        None,
    );
    assert_symmetric_block_2x2_parity(
        "block-diagonal + dense row (C = Some)",
        &a_blk,
        &b_blk,
        Some(&c_blk),
    );

    // 3. Diagonal-only A (10x10) with sparse bipartite B (6x10).
    let a_diag = CscMat::from_triplets(
        10,
        10,
        &(0..10).map(|i| (i, i, 1.0 + i as f64)).collect::<Vec<_>>(),
    )
    .unwrap();
    let b_bip = CscMat::from_triplets(
        6,
        10,
        &[
            (0, 0, 1.0),
            (0, 3, -1.0),
            (1, 1, 2.0),
            (1, 7, 0.5),
            (2, 2, -3.0),
            (2, 9, 1.5),
            (4, 0, 0.25),
            (4, 5, -0.75),
            (5, 8, 4.0),
        ],
    )
    .unwrap();
    assert_symmetric_block_2x2_parity("diagonal A + bipartite B", &a_diag, &b_bip, None);

    // 4. Boundary cases: empty A, empty B, C-only, m = 0, n = 0, and 0x0.
    let a_empty = CscMat::zeros(6, 6).unwrap();
    let b_small =
        CscMat::from_triplets(4, 6, &[(0, 0, 1.0), (0, 5, -2.0), (2, 1, 3.0), (3, 4, 0.5)])
            .unwrap();
    let c_small = CscMat::from_triplets(
        4,
        4,
        &[(0, 0, -1.0), (0, 2, 0.5), (2, 3, -0.25), (3, 3, -2.0)],
    )
    .unwrap();
    assert_symmetric_block_2x2_parity("empty A with B (C = None)", &a_empty, &b_small, None);
    assert_symmetric_block_2x2_parity(
        "empty A with B (C = Some)",
        &a_empty,
        &b_small,
        Some(&c_small),
    );

    let a_small =
        CscMat::from_triplets(6, 6, &[(0, 0, 2.0), (0, 3, -1.0), (2, 5, 0.5), (5, 5, 3.0)])
            .unwrap();
    let b_empty = CscMat::zeros(4, 6).unwrap();
    assert_symmetric_block_2x2_parity("A with empty B (C = None)", &a_small, &b_empty, None);
    assert_symmetric_block_2x2_parity(
        "block-diagonal A and C with empty B",
        &a_small,
        &b_empty,
        Some(&c_small),
    );

    let b_m0 = CscMat::zeros(0, 6).unwrap();
    let c_0x0 = CscMat::zeros(0, 0).unwrap();
    assert_symmetric_block_2x2_parity("m = 0 (C = None)", &a_small, &b_m0, None);
    assert_symmetric_block_2x2_parity("m = 0 (C = Some 0x0)", &a_small, &b_m0, Some(&c_0x0));

    let a_n0 = CscMat::zeros(0, 0).unwrap();
    let b_n0 = CscMat::zeros(4, 0).unwrap();
    assert_symmetric_block_2x2_parity("n = 0 (C = None)", &a_n0, &b_n0, None);
    assert_symmetric_block_2x2_parity("n = 0 (C = Some)", &a_n0, &b_n0, Some(&c_small));

    let b_0x0 = CscMat::zeros(0, 0).unwrap();
    assert_symmetric_block_2x2_parity("n = 0, m = 0", &a_n0, &b_0x0, None);
}

#[test]
fn symmetric_block_2x2_upper_fail_closed_regressions() {
    let a_rect = CscMat::zeros(3, 2).unwrap();
    let b_1x3 = CscMat::zeros(1, 3).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(a_rect.as_view(), b_1x3.as_view(), None),
        Err(Error::DimensionMismatch { .. })
    ));

    let a_3x3 = CscMat::zeros(3, 3).unwrap();
    let b_bad_cols = CscMat::zeros(2, 4).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(a_3x3.as_view(), b_bad_cols.as_view(), None),
        Err(Error::DimensionMismatch { .. })
    ));

    let c_bad_dim = CscMat::zeros(2, 2).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(
            a_3x3.as_view(),
            b_1x3.as_view(),
            Some(c_bad_dim.as_view())
        ),
        Err(Error::DimensionMismatch { .. })
    ));

    let a_lower = CscMat::from_triplets(3, 3, &[(0, 0, 1.0), (1, 0, 2.0)]).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(a_lower.as_view(), b_1x3.as_view(), None),
        Err(Error::InvalidInput { .. })
    ));
    let b_2x3 = CscMat::zeros(2, 3).unwrap();
    let c_lower = CscMat::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, -2.0)]).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(
            a_3x3.as_view(),
            b_2x3.as_view(),
            Some(c_lower.as_view())
        ),
        Err(Error::InvalidInput { .. })
    ));

    // Non-finite inputs fail closed at CscView construction.
    assert!(matches!(
        CscView::new(2, 2, &[0, 1, 2], &[0, 1], &[1.0, f64::NAN]),
        Err(Error::NonFiniteInput { index: 1, .. })
    ));
    assert!(matches!(
        CscView::new(1, 2, &[0, 1, 1], &[0], &[f64::INFINITY]),
        Err(Error::NonFiniteInput { index: 0, .. })
    ));

    // usize::MAX dimension overflows fail closed without panicking.
    let a_1x1 = CscMat::zeros(1, 1).unwrap();
    let b_max = CscView::new(usize::MAX, 1, &[0, 0], &[], &[]).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(a_1x1.as_view(), b_max, None),
        Err(Error::InvalidInput { .. })
    ));
    let b_max_m1 = CscView::new(usize::MAX - 1, 1, &[0, 0], &[], &[]).unwrap();
    assert!(matches!(
        CscMat::from_symmetric_block_2x2_upper(a_1x1.as_view(), b_max_m1, None),
        Err(Error::InvalidInput { .. })
    ));
}

#[allow(
    clippy::expect_used,
    reason = "generated test graphs are structurally valid CSC patterns"
)]
fn check_with_dense_factor(label: &str, adj: &Graph, dense_factor: f64) -> AmdOrder {
    let n = adj.len();
    let mut first: Option<AmdOrder> = None;
    for storage in ["lower", "upper", "full"] {
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        for (col, neighbors) in adj.iter().enumerate() {
            for (row, &linked) in neighbors.iter().enumerate() {
                let stored = match storage {
                    "lower" => linked && row > col,
                    "upper" => linked && row < col,
                    _ => linked || row == col,
                };
                if stored {
                    rows.push(row);
                }
            }
            ptr.push(rows.len());
        }

        let order = amd_order_with_dense_factor(n, &ptr, &rows, dense_factor).expect("valid graph");
        let values = vec![1.0; rows.len()];
        let view = CscView::new(n, n, &ptr, &rows, &values).expect("valid CSC view");
        let order_csc = amd_order_csc_with_dense_factor(view, dense_factor).expect("valid CSC");
        assert_eq!(
            order, order_csc,
            "{label} {storage} factor={dense_factor} raw vs csc"
        );
        if dense_factor.to_bits() == 10.0_f64.to_bits() {
            assert_eq!(order, amd_order(n, &ptr, &rows).expect("default amd_order"));
            assert_eq!(
                order_csc,
                amd_order_csc(view).expect("default amd_order_csc")
            );
        }

        let perm = order.perm();
        assert_eq!(perm.len(), n);
        assert_eq!(order.inv_perm().len(), n);
        for (k, &vertex) in perm.iter().enumerate() {
            assert_eq!(order.inv_perm().get(vertex), Some(&k));
        }
        let exact_lnz = elimination_lnz(adj.clone(), perm);
        assert_eq!(
            order.estimated_lnz(),
            exact_lnz,
            "{label} {storage} factor={dense_factor} estimated_lnz vs explicit elimination"
        );
        assert_eq!(
            strict_lnz_for_order(n, &ptr, &rows, perm).expect("valid perm") + n,
            exact_lnz,
            "{label} {storage} factor={dense_factor} strict_lnz + n"
        );

        if let Some(prev) = &first {
            assert_eq!(
                prev, &order,
                "{label} factor={dense_factor} lower vs {storage}"
            );
        } else {
            first = Some(order);
        }
    }
    first.expect("three storage modes checked")
}

#[test]
fn dense_factor_controls_deferral_preserves_exact_elimination_lnz_and_fails_closed() {
    let factors = [
        0.0_f64,
        -0.0,
        1.0,
        1.8,
        10.0,
        15.0,
        1.0e300,
        f64::MAX,
        f64::INFINITY,
    ];

    // 1. Empty (n = 0) and singleton (n = 1) graphs across all valid dense_factor values.
    for n in [0_usize, 1] {
        let g = graph(n, |_, _| false);
        for &f in &factors {
            let ord = check_with_dense_factor(&format!("trivial n={n}"), &g, f);
            assert_eq!(ord.estimated_lnz(), n);
        }
    }

    // 2. n = 144 (sqrt(n) = 12): star hub 0 connected to leaves 1..=125 (degree 125) plus an
    //    independent K_18 clique on 126..144 (degree 17).
    //    - dense_factor = 10.0 -> tau = 120 < 125: hub 0 deferred strictly last after K_18.
    //    - dense_factor = 15.0 (1.5x default) and +Inf -> tau >= 144 >= 125: hub 0 stays in the
    //      quotient graph and is eliminated with its leaves before K_18.
    let star_and_clique = graph(144, |i, j| (i == 0 && j <= 125) || (i >= 126 && j >= 126));
    let ord_144_0 = check_with_dense_factor("star+K18", &star_and_clique, 0.0);
    let ord_144_neg0 = check_with_dense_factor("star+K18", &star_and_clique, -0.0);
    let ord_144_10 = check_with_dense_factor("star+K18", &star_and_clique, 10.0);
    let ord_144_15 = check_with_dense_factor("star+K18", &star_and_clique, 15.0);
    let ord_144_big = check_with_dense_factor("star+K18", &star_and_clique, 1.0e300);
    let ord_144_inf = check_with_dense_factor("star+K18", &star_and_clique, f64::INFINITY);

    assert_eq!(ord_144_0, ord_144_neg0);
    assert_eq!(ord_144_10.perm()[143], 0);
    assert!(ord_144_15.inv_perm()[0] <= 125);
    assert_eq!(ord_144_15, ord_144_big);
    assert_eq!(ord_144_15, ord_144_inf);
    assert_ne!(ord_144_10, ord_144_15);

    // 3. n = 100 (sqrt(n) = 10): two disjoint K_35 cliques (`0..35` and `35..70`, degrees 34..35),
    //    isolated vertices `70..99`, and bridge vertex `99` connecting `25..35` and `60..70`
    //    (degree 20).
    //    - At dense_factor = 0.0 / 1.0 / 1.8 (`tau <= 18 < 20`): cliques and bridge `99` are
    //      deferred in vertex order (`0..70` before `99`), giving zero cross-clique fill
    //      (`estimated_lnz = 100 + 2 * 595 + 20 = 1310`).
    //    - At dense_factor = 10.0 / 15.0 / +Inf (`tau = 100 > 35`): bridge `99` has minimum
    //      non-isolated degree (`20 < 34`) and is eliminated before the cliques, creating 10x10
    //      cross-clique fill (`estimated_lnz = 1310 + 100 = 1410`).
    let bridge_cliques = graph(100, |i, j| {
        (j < 35)
            || (i >= 35 && j < 70)
            || (j == 99 && ((25..35).contains(&i) || (60..70).contains(&i)))
    });
    let ord_100_0 = check_with_dense_factor("bridge-cliques", &bridge_cliques, 0.0);
    let ord_100_1 = check_with_dense_factor("bridge-cliques", &bridge_cliques, 1.0);
    let ord_100_18 = check_with_dense_factor("bridge-cliques", &bridge_cliques, 1.8);
    let ord_100_10 = check_with_dense_factor("bridge-cliques", &bridge_cliques, 10.0);
    let ord_100_15 = check_with_dense_factor("bridge-cliques", &bridge_cliques, 15.0);
    let ord_100_inf = check_with_dense_factor("bridge-cliques", &bridge_cliques, f64::INFINITY);

    assert_eq!(ord_100_0.estimated_lnz(), 1310);
    assert_eq!(ord_100_1.estimated_lnz(), 1310);
    assert_eq!(ord_100_18.estimated_lnz(), 1310);
    assert!(ord_100_10.estimated_lnz() >= 1410);
    assert_eq!(ord_100_10, ord_100_15);
    assert_eq!(ord_100_10, ord_100_inf);

    // 4. Symmetric 2x2 block upper CSC (`from_symmetric_block_2x2_upper`) parity across factors.
    let mut a_triplets = Vec::new();
    for j in 0..24 {
        a_triplets.push((j, j, 3.0));
        if j > 0 {
            a_triplets.push((j - 1, j, -0.25));
        }
    }
    let mut b_triplets = Vec::new();
    for c in 0..24 {
        b_triplets.push((0, c, 1.0));
        b_triplets.push((1 + (c % 5), c, -0.5));
    }
    let a_up = CscMat::from_triplets(24, 24, &a_triplets).unwrap();
    let b_mat = CscMat::from_triplets(6, 24, &b_triplets).unwrap();
    let blk =
        CscMat::from_symmetric_block_2x2_upper(a_up.as_view(), b_mat.as_view(), None).unwrap();
    for &f in &factors {
        let ord_csc = amd_order_csc_with_dense_factor(blk.as_view(), f).unwrap();
        let ord_raw =
            amd_order_with_dense_factor(blk.nrows(), blk.col_ptr(), blk.row_idx(), f).unwrap();
        assert_eq!(ord_csc, ord_raw);
        assert_eq!(
            strict_lnz_for_order(blk.nrows(), blk.col_ptr(), blk.row_idx(), ord_csc.perm())
                .unwrap()
                + blk.nrows(),
            ord_csc.estimated_lnz()
        );
    }

    // 5. Fail-closed validation for NaN, negative values, and -Infinity.
    assert!(matches!(
        amd_order_with_dense_factor(2, &[0, 0, 0], &[], f64::NAN),
        Err(Error::NonFiniteInput { name, index: 0 }) if name == "dense_factor"
    ));
    assert!(matches!(
        amd_order_csc_with_dense_factor(blk.as_view(), f64::NAN),
        Err(Error::NonFiniteInput { name, index: 0 }) if name == "dense_factor"
    ));
    let mut bc_triplets = Vec::new();
    for (i, row) in bridge_cliques.iter().enumerate() {
        bc_triplets.push((i, i, 4.0));
        for (j, &edge) in row[..i].iter().enumerate() {
            if edge {
                bc_triplets.push((i, j, -0.1));
            }
        }
    }
    let bridge_csc =
        CscMat::from_triplets(bridge_cliques.len(), bridge_cliques.len(), &bc_triplets).unwrap();

    for bad in [-1.0, -1.0e-15, f64::NEG_INFINITY] {
        assert!(matches!(
            amd_order_with_dense_factor(2, &[0, 0, 0], &[], bad),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            amd_order_csc_with_dense_factor(blk.as_view(), bad),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            linearspan_sparse::SymbolicSparseCholesky::analyze_with_dense_factor(
                bridge_csc.as_view(),
                bad
            ),
            Err(Error::InvalidInput { .. })
        ));
    }

    // 6. SymbolicSparseCholesky::analyze_with_dense_factor matches amd_order_csc_with_dense_factor
    //    on lower-stored graphs across all dense_factor regimes.
    for &f in &factors {
        let sym = linearspan_sparse::SymbolicSparseCholesky::analyze_with_dense_factor(
            bridge_csc.as_view(),
            f,
        )
        .unwrap();
        let ord = amd_order_csc_with_dense_factor(bridge_csc.as_view(), f).unwrap();
        assert_eq!(sym.perm(), ord.perm());
        assert_eq!(sym.inv_perm(), ord.inv_perm());
        assert_eq!(sym.nnz_l(), ord.estimated_lnz());
    }
}

#[test]
fn symbolic_cholesky_3d_supernodal_preserves_exact_amd_lnz_and_strict_upper_isolation() {
    let side = 12_usize;
    let n = side * side * side;
    let mut lower_trip = Vec::with_capacity(4 * n);
    let mut noisy_upper_trip = Vec::with_capacity(7 * n);
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let u = (z * side + y) * side + x;
                lower_trip.push((u, u, 6.1));
                noisy_upper_trip.push((u, u, 6.1));
                if u + 5 < n {
                    // Unread strict-upper structural edge (`row < col`) that does not exist in lower triangle.
                    noisy_upper_trip.push((u, u + 5, 999.0));
                }
                for (cond, v) in [
                    (x + 1 < side, u + 1),
                    (y + 1 < side, u + side),
                    (z + 1 < side, u + side * side),
                ] {
                    if cond {
                        lower_trip.push((v, u, -1.0));
                        noisy_upper_trip.push((v, u, -1.0));
                    }
                }
            }
        }
    }
    let lower_csc = CscMat::from_triplets(n, n, &lower_trip).unwrap();
    let noisy_csc = CscMat::from_triplets(n, n, &noisy_upper_trip).unwrap();

    let ord_lower = amd_order_csc(lower_csc.as_view()).unwrap();
    let sym_lower =
        linearspan_sparse::SymbolicSparseCholesky::analyze(lower_csc.as_view()).unwrap();
    let sym_noisy =
        linearspan_sparse::SymbolicSparseCholesky::analyze(noisy_csc.as_view()).unwrap();

    assert_eq!(sym_lower, sym_noisy);
    assert_eq!(sym_lower.perm(), ord_lower.perm());
    assert_eq!(sym_lower.inv_perm(), ord_lower.inv_perm());
    assert_eq!(sym_lower.nnz_l(), ord_lower.estimated_lnz());
    assert_eq!(sym_lower.col_ptr()[n], sym_lower.nnz_l());
}
