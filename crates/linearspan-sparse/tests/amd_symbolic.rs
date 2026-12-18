//! Check AMD's symbolic count by eliminating vertices directly in the original graph.

use linearspan_blas as _;
use linearspan_core as _;
use linearspan_sparse::{CscView, amd_order, amd_order_csc};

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
    // Both hubs exceed the dense threshold of 10 * floor(sqrt(128)).
    check(
        "two dense rows and a path",
        graph(128, |i, j| i < 2 || j == i + 1),
    );
    check("block arrow", graph(43, |i, j| i / 5 == j / 5 || j >= 40));
    // KKT [H A^T; A 0], with tridiagonal H and overlapping constraint supports.
    check(
        "KKT",
        graph(36, |i, j| {
            if j < 24 {
                j == i + 1
            } else {
                i < 24 && (i / 2 == j - 24 || i % 12 == j - 24)
            }
        }),
    );
}
