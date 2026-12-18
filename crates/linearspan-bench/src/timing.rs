//! Elapsed nanoseconds for whole samples in chronological order. A warm-up
//! sample uses the same loop count as a timed one. No formatting, sorting
//! or validation occurs inside the timed closures.

use std::time::Instant;

pub(crate) struct Timing {
    pub(crate) median_ns: f64,
    pub(crate) min_ns: f64,
    pub(crate) warmups: usize,
    pub(crate) inner: usize,
    pub(crate) elapsed_ns: Vec<u128>,
}

impl Timing {
    fn new(warmups: usize, inner: usize, elapsed_ns: Vec<u128>) -> Result<Self, String> {
        if inner == 0 || elapsed_ns.is_empty() || elapsed_ns.contains(&0) {
            return Err("missing sample or insufficient timer resolution".into());
        }
        let mut sorted = elapsed_ns.clone();
        sorted.sort_unstable();
        let per_call = |x: u128| x as f64 / inner as f64;
        let mid = sorted.len() / 2;
        let median_ns = if sorted.len().is_multiple_of(2) {
            (per_call(sorted[mid - 1]) + per_call(sorted[mid])) / 2.
        } else {
            per_call(sorted[mid])
        };
        Ok(Self {
            median_ns,
            min_ns: per_call(sorted[0]),
            warmups,
            inner,
            elapsed_ns,
        })
    }

    pub(crate) fn raw(&self) -> String {
        self.elapsed_ns
            .iter()
            .map(u128::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn sample(inner: usize, f: &mut impl FnMut() -> Result<(), String>) -> Result<u128, String> {
    let start = Instant::now();
    for _ in 0..inner {
        f()?;
    }
    Ok(start.elapsed().as_nanos())
}

/// Each side runs once per round. Alternate the first timed side to
/// distribute thermal drift and cache order across both implementations.
/// An even number of timed rounds gives each side the same number of
/// consecutive batches, independent of which side ends the warm-up.
pub(crate) fn pair(
    warmups: usize,
    samples: usize,
    inner: usize,
    mut left: impl FnMut() -> Result<(), String>,
    mut right: impl FnMut() -> Result<(), String>,
) -> Result<(Timing, Timing), String> {
    if warmups == 0 || samples == 0 || !samples.is_multiple_of(2) {
        return Err("paired timing requires a warm-up and a positive even sample count".into());
    }
    let rounds = warmups.checked_add(samples).ok_or("too many rounds")?;
    let mut a = Vec::with_capacity(samples);
    let mut b = Vec::with_capacity(samples);
    for i in 0..rounds {
        let (x, y) = if i.is_multiple_of(2) {
            (sample(inner, &mut left)?, sample(inner, &mut right)?)
        } else {
            let y = sample(inner, &mut right)?;
            (sample(inner, &mut left)?, y)
        };
        if i >= warmups {
            a.push(x);
            b.push(y);
        }
    }
    Ok((
        Timing::new(warmups, inner, a)?,
        Timing::new(warmups, inner, b)?,
    ))
}

/// Single-sided diagnostics, including the original
/// unpivoted QR observation on each unmodified design.
pub(crate) fn measure(
    warmups: usize,
    samples: usize,
    inner: usize,
    mut f: impl FnMut() -> Result<(), String>,
) -> Result<Timing, String> {
    for _ in 0..warmups {
        sample(inner, &mut f)?;
    }
    let values = (0..samples)
        .map(|_| sample(inner, &mut f))
        .collect::<Result<_, _>>()?;
    Timing::new(warmups, inner, values)
}

#[cfg(test)]
mod tests {
    use super::{Timing, pair};
    use std::cell::RefCell;

    #[test]
    fn alternates_both_sides_and_excludes_warmups() {
        let order = RefCell::new(Vec::new());
        let (a, b) = pair(
            1,
            4,
            2,
            || {
                order.borrow_mut().push('a');
                Ok(())
            },
            || {
                order.borrow_mut().push('b');
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            order.into_inner().into_iter().collect::<String>(),
            "aabbbbaaaabbbbaaaabb"
        );
        assert_eq!(a.elapsed_ns.len(), 4);
        assert_eq!(b.elapsed_ns.len(), 4);
        let t = Timing::new(1, 2, vec![16, 4, 8, 6]).unwrap();
        assert_eq!((t.median_ns, t.min_ns), (3.5, 2.));
        assert_eq!(t.raw(), "16,4,8,6");
        assert!(Timing::new(0, 2, vec![0]).is_err());
    }

    #[test]
    fn timed_rounds_balance_repeats_after_either_warmup_order() {
        for warmups in [1, 2] {
            let order = RefCell::new(Vec::new());
            pair(
                warmups,
                10,
                1,
                || {
                    order.borrow_mut().push(0);
                    Ok(())
                },
                || {
                    order.borrow_mut().push(1);
                    Ok(())
                },
            )
            .unwrap();
            let order = order.into_inner();
            let mut repeats = [0; 2];
            for round in 0..10 {
                let i = 2 * (warmups + round);
                assert_ne!(order[i], order[i + 1]);
                if order[i] == order[i - 1] {
                    repeats[order[i]] += 1;
                }
            }
            assert_eq!(repeats, [5, 5]);
        }
        for n in [0, 3, 9] {
            assert!(pair(2, n, 1, || panic!(), || panic!()).is_err());
        }
        assert!(pair(0, 10, 1, || panic!(), || panic!()).is_err());
    }

    #[test]
    fn errors_stop_the_current_pair() {
        let mut right_count = 0;
        let failed = pair(
            1,
            6,
            1,
            || Err("factorization failed".into()),
            || {
                right_count += 1;
                Ok(())
            },
        );
        assert!(failed.is_err());
        assert_eq!(right_count, 0);
    }
}
