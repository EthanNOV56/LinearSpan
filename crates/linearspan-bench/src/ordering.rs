//! Compare symbolic fill for bipartite patterns against explicit graph elimination.
//! The pinned AMD implementation chooses an independent elimination order.
//! Its estimate may differ from the strict count for that permutation.

use linearspan::{amd_order, strict_lnz_for_order};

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
    left: usize,
    right: usize,
    edge: impl Fn(usize, usize) -> bool,
    reference: (usize, usize, usize),
) -> Pattern {
    let n = left + right;
    let mut ptr = vec![0];
    let mut rows = Vec::new();
    // Store the upper triangle and the full diagonal.
    for j in 0..n {
        if j >= left {
            rows.extend((0..left).filter(|&i| edge(i, j - left)));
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
        let control = amd::Control::default();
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

pub(crate) fn verify() -> Result<usize, String> {
    let cases = fixtures();
    for case in &cases {
        case.verify()?;
    }
    Ok(cases.len())
}

#[cfg(test)]
mod tests {
    #[test]
    fn permutation_and_inverse_can_have_different_fill() {
        assert_eq!(super::verify().unwrap(), 4);
        let case = &super::fixtures()[2];
        let (perm, inv, _) = case.ordering().unwrap();
        assert_eq!(case.strict(&perm).unwrap(), 4062);
        assert_eq!(case.strict(&inv).unwrap(), 4241);
    }
}
