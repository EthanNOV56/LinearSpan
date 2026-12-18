//! Assembled upper KKT patterns for the book controls in alfa.rs.
//!
//! AMD 0.2.2 uses the QDLDL dense threshold multiplier of 1.5 here.
//! Its Info.lnz is an estimate. Independent elimination below computes
//! the exact strict count for each permutation. The reported CSC sizes
//! cover only the factor's three arrays, excluding the separate diagonal.
#![allow(clippy::print_stdout, reason = "Benchmark CLI emits TSV on stdout")]

use std::alloc::Layout;
use std::hint::black_box;

use linearspan::{amd_order, strict_lnz_for_order};

use crate::timing::measure;

struct Pattern {
    name: &'static str,
    n: usize,
    ptr: Vec<usize>,
    rows: Vec<usize>,
    // Expected strict count, Info.lnz and dense rows for the pinned AMD.
    reference: (usize, usize, usize),
}

fn pattern(
    name: &'static str,
    primal: usize,
    dual: usize,
    edge: impl Fn(usize, usize) -> bool,
    reference: (usize, usize, usize),
) -> Pattern {
    let n = primal + dual;
    let mut ptr = vec![0];
    let mut rows = Vec::new();
    // All primal and dual diagonals are structurally present.
    for j in 0..n {
        if j >= primal {
            rows.extend((0..primal).filter(|&i| edge(i, j - primal)));
        }
        rows.push(j);
        ptr.push(rows.len());
    }
    Pattern {
        name,
        n,
        ptr,
        rows,
        reference,
    }
}

fn ties(name: &'static str, k: usize) -> Pattern {
    // Each set bit replaces one edge by a k-by-k complete bipartite block.
    let mask = [3, 15, 15, 12, 7, 3, 12];
    let count = (57 * k * k - 7 * k) / 2;
    pattern(
        name,
        4 * k,
        7 * k,
        |i, j| mask[j / k] & (1 << (i / k)) != 0,
        (count, count, 0),
    )
}

fn fixtures() -> [Pattern; 4] {
    [
        pattern("K(3,2)", 3, 2, |_, _| true, (7, 8, 0)),
        ties("ties", 1),
        ties("ties-x12", 12),
        pattern(
            "dense-row",
            234,
            2,
            |i, j| if j == 0 { i < 233 } else { i >= 232 },
            (236, 237, 1),
        ),
    ]
}

impl Pattern {
    fn ordering(&self) -> Result<(Vec<usize>, Vec<usize>, amd::Info), String> {
        let mut control = amd::Control::default();
        control.dense *= 1.5;
        amd::order(self.n, &self.ptr, &self.rows, &control)
            .map_err(|err| format!("{} AMD {err:?}", self.name))
    }

    // Simulate clique fill on small graphs. This deliberately uses neither
    // elimination trees nor column counts and stays outside timed closures.
    fn explicit(&self, perm: &[usize]) -> usize {
        let mut adj = vec![vec![false; self.n]; self.n];
        for (j, bounds) in self.ptr.windows(2).enumerate() {
            for &i in &self.rows[bounds[0]..bounds[1]] {
                adj[i][j] = i != j;
                adj[j][i] = i != j;
            }
        }
        let mut count = 0;
        for &v in perm {
            let remaining: Vec<_> = (0..self.n).filter(|&i| adj[v][i]).collect();
            count += remaining.len();
            for &i in &remaining {
                adj[i][v] = false;
                for &j in &remaining {
                    adj[i][j] = i != j;
                }
            }
        }
        count
    }

    fn strict(&self, perm: &[usize]) -> Result<usize, String> {
        strict_lnz_for_order(self.n, &self.ptr, &self.rows, perm).map_err(|e| e.to_string())
    }

    fn verify(&self) -> Result<(), String> {
        let (perm, inv, info) = self.ordering()?;
        let own = amd_order(self.n, &self.ptr, &self.rows).map_err(|e| e.to_string())?;
        let strict = self.strict(&perm)?;
        let observed = (strict, info.lnz, info.n_dense);
        if observed != self.reference
            || strict != self.explicit(&perm)
            || !perm.iter().enumerate().all(|(k, &i)| inv[i] == k)
            || self.strict(&inv)? != self.explicit(&inv)
            || self.strict(own.perm())? != self.explicit(own.perm())
            || own.estimated_lnz() != self.strict(own.perm())? + self.n
        {
            return Err(format!(
                "{} symbolic count mismatch, AMD {observed:?} expected {:?}",
                self.name, self.reference
            ));
        }
        Ok(())
    }
}

/// Bytes addressed by column pointers, row indices and values of strict L.
/// Each array must satisfy the allocation layout limit independently.
fn payload(n: usize, strict: usize) -> Option<usize> {
    let ptr = Layout::array::<usize>(n.checked_add(1)?).ok()?.size();
    let rows = Layout::array::<usize>(strict).ok()?.size();
    let values = Layout::array::<f64>(strict).ok()?.size();
    ptr.checked_add(rows)?.checked_add(values)
}

pub(crate) fn verify() -> Result<usize, String> {
    let cases = fixtures();
    for case in &cases {
        case.verify()?;
    }
    Ok(cases.len())
}

pub(crate) fn benchmark() -> Result<(), String> {
    println!(
        "case\tn\tupper_nnz\tls_strict\tamd_strict\tamd_estimate\tamd_L_bytes\tls_order_exact_ns\tamd_order_estimate_ns\tls_count_amd_perm_ns"
    );
    for case in fixtures() {
        case.verify()?;
        let (perm, _, info) = case.ordering()?;
        let owned = amd_order(case.n, &case.ptr, &case.rows).map_err(|e| e.to_string())?;
        let strict = case.strict(&perm)?;
        let bytes = payload(case.n, strict).ok_or("strict CSC layout overflow")?;
        let iters = if case.n < 100 { 200 } else { 20 };
        let ls = measure(2, 11, iters, || {
            black_box(amd_order(case.n, &case.ptr, &case.rows).map_err(|e| e.to_string())?);
            Ok(())
        })?;
        let reference = measure(2, 11, iters, || {
            black_box(case.ordering()?);
            Ok(())
        })?;
        let count = measure(2, 11, iters, || {
            black_box(case.strict(&perm)?);
            Ok(())
        })?;
        println!(
            "{}\t{}\t{}\t{}\t{strict}\t{}\t{bytes}\t{}\t{}\t{}",
            case.name,
            case.n,
            case.rows.len(),
            owned.estimated_lnz() - case.n,
            info.lnz,
            ls.median_ns,
            reference.median_ns,
            count.median_ns
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{fixtures, payload, verify};

    #[test]
    fn actual_amd_orders_and_factor_payload() {
        assert_eq!(verify().unwrap(), 4);
        let case = &fixtures()[2];
        let (perm, inv, _) = case.ordering().unwrap();
        assert_eq!(case.strict(&perm).unwrap(), 4062);
        assert_eq!(case.strict(&inv).unwrap(), 4241);
        let need = payload(case.n, 4062).unwrap();
        assert_eq!(need, 4195 * size_of::<usize>() + 4062 * size_of::<f64>());
        if size_of::<usize>() == 8 {
            assert_eq!(need, 66_056);
            assert_eq!(
                [66_055, 66_056, 66_057].map(|cap| need <= cap),
                [false, true, true]
            );
        }
        assert_eq!(payload(usize::MAX, 0), None);
        assert_eq!(payload(0, usize::MAX), None);
        let max_index = isize::MAX as usize / size_of::<usize>();
        assert_eq!(payload(0, max_index + 1), None);
        assert_eq!(payload(1, max_index), None);
    }
}
