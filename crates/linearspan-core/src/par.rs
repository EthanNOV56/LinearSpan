//! Parallelism policies, pluggable custom-pool executor hook, outer-Rayon nesting guard,
//! FLOP-gated auto-parallelism thresholds, and deterministic fixed-chunk dispatch.

/// Execution parallelism policy for LinearSpan kernels and decompositions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Par {
    /// Strictly single-threaded deterministic execution (`0` thread-pool overhead).
    ///
    /// Default execution mode when no parallel runtime feature is enabled and required
    /// whenever callers already parallelize externally (e.g., across cross-validation folds,
    /// rebalance dates, or tree nodes).
    #[default]
    Seq,
    /// Automatic FLOP-gated parallelism respecting active thread-pool nesting guards.
    ///
    /// Falls back to [`Par::Seq`] when compiled without a parallel backend, when executing
    /// inside an outer worker thread, or when workload FLOPs fall below the threading threshold.
    Auto,
    /// Explicit thread budget (`0` or `1` runs sequentially).
    Threads(usize),
}

impl Par {
    /// Upper bound on partitions for [`execute_chunks`] in the current context.
    ///
    /// Dense solvers reserve panel scratch using the same budget that runs a
    /// kernel. [`Par::Auto`] queries the active Rayon pool, which can be
    /// smaller than the available hardware. Explicit budgets count logical
    /// partitions. Worker nesting and builds without Rayon give one. Kernels
    /// may further limit this by problem size.
    #[inline]
    #[must_use]
    pub fn partition_budget(self) -> usize {
        #[cfg(feature = "rayon")]
        {
            if matches!(self, Self::Seq | Self::Threads(0 | 1)) || in_outer_rayon_worker() {
                return 1;
            }
            match self {
                Self::Auto => rayon::current_num_threads().max(1),
                Self::Threads(n) => n,
                Self::Seq => 1,
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            1
        }
    }
}

/// Policy for one kernel call, optionally tied to the worker that is driving
/// a batch. Pass a regular [`Par`] directly, or reuse the token supplied by
/// [`Par::with_batch`] for repeated panel fits and risk solves.
///
/// A token cannot escape its batch or travel to other threads.
///
/// ```compile_fail
/// use linearspan_core::Par;
/// let token = Par::Threads(4).with_batch(|batch| batch);
/// ```
///
/// ```compile_fail
/// use linearspan_core::Par;
/// Par::Threads(4).with_batch(|batch| std::thread::scope(|s| {
///     s.spawn(move || { let _copy = batch; });
/// }));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Execution<'batch> {
    par: Par,
    #[cfg(feature = "rayon")]
    root: bool,
    // A shared reference to Cell is neither Send nor Sync.
    local: std::marker::PhantomData<&'batch std::cell::Cell<()>>,
}

impl From<Par> for Execution<'_> {
    #[inline]
    fn from(par: Par) -> Self {
        Self {
            par,
            #[cfg(feature = "rayon")]
            root: false,
            local: std::marker::PhantomData,
        }
    }
}

#[cfg(feature = "rayon")]
thread_local! {
    // Enabled only inside a library kernel entered through a batch token.
    // Clear before handing control to Rayon, including on the worker that
    // invoked the kernel. Ordinary callers and nested tasks stay guarded.
    static BATCH_ROOT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "rayon")]
struct BatchGuard(bool);

#[cfg(feature = "rayon")]
impl BatchGuard {
    #[inline]
    fn set(value: bool) -> Self {
        Self(BATCH_ROOT.replace(value))
    }
}

#[cfg(feature = "rayon")]
impl Drop for BatchGuard {
    #[inline]
    fn drop(&mut self) {
        BATCH_ROOT.set(self.0);
    }
}

impl Execution<'_> {
    /// Maximum number of partitions in this execution context, before a
    /// kernel applies any size thresholds. Useful for sizing reusable scratch.
    #[inline]
    #[must_use]
    pub fn partition_budget(self) -> usize {
        self.run(Par::partition_budget)
    }

    // For BLAS and dense dispatch only. Nested kernel calls with a plain
    // Par inherit the current kernel context. User code runs outside it.
    #[doc(hidden)]
    #[inline]
    pub fn run<T>(self, kernel: impl FnOnce(Par) -> T) -> T {
        #[cfg(feature = "rayon")]
        let _guard = self.root.then(|| BatchGuard::set(true));
        kernel(self.par)
    }
}

impl Par {
    /// Enter a parallel pool once for a sequence of reusable kernel calls.
    ///
    /// Pass the same [`Execution`] token to each call instead of `self`.
    /// With Rayon enabled, a parallel request from outside the pool moves
    /// the batch to a worker. This amortizes task submission and lets
    /// warmed kernels avoid the external queue's periodic allocations.
    /// Pool entry and scratch growth may allocate. A batch started inside
    /// an existing worker runs sequentially, as do [`Par::Seq`], thread
    /// budgets below two and builds without Rayon.
    ///
    /// ```
    /// use linearspan_core::Par;
    /// let budget = Par::Threads(4).with_batch(|batch| batch.partition_budget());
    /// assert!((1..=4).contains(&budget));
    /// ```
    #[inline]
    pub fn with_batch<T: Send>(self, f: impl for<'a> FnOnce(Execution<'a>) -> T + Send) -> T {
        if matches!(self, Self::Seq | Self::Threads(0 | 1)) {
            return f(Self::Seq.into());
        }
        #[cfg(feature = "rayon")]
        if rayon::current_thread_index().is_none() {
            return rayon::scope(|_| {
                f(Execution {
                    root: true,
                    ..self.into()
                })
            });
        }
        f(Self::Seq.into())
    }
}

/// Single-method standalone callback interface for partitioning an index range
/// `0..total` across a custom thread pool without depending on `rayon`.
///
/// Note that LinearSpan's built-in BLAS and solver entry points currently
/// dispatch via [`Par`] / [`Execution`] rather than taking `&dyn ParallelExecutor`.
/// Applications using a custom pool can implement this trait and invoke
/// [`Self::par_for_each_chunk`] directly around [`Par::Seq`] inner kernels.
///
/// Implementations must partition `0..total` into disjoint contiguous non-empty half-open
/// ranges `[start, end)` whose union equals `0..total` and must never invoke `f` when
/// `total == 0`.
pub trait ParallelExecutor: Sync {
    /// Execute `f(start, end)` across disjoint contiguous chunks partitioning `0..total`,
    /// respecting a minimum chunk granularity of `min_chunk.max(1)`.
    fn par_for_each_chunk(&self, total: usize, min_chunk: usize, f: &(dyn Fn(usize, usize) + Sync));
}

/// Strictly single-threaded [`ParallelExecutor`] executing `f(0, total)` inline with zero
/// synchronization overhead.
///
/// Like [`ParallelExecutor`], this is a standalone callback interface; LinearSpan
/// kernels themselves dispatch via [`Par`] / [`Execution`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeqExecutor;

impl ParallelExecutor for SeqExecutor {
    #[inline]
    fn par_for_each_chunk(
        &self,
        total: usize,
        _min_chunk: usize,
        f: &(dyn Fn(usize, usize) + Sync),
    ) {
        if total > 0 {
            f(0, total);
        }
    }
}

/// Returns `true` when currently executing inside an outer Rayon worker thread.
///
/// Always returns `false` when the optional `rayon` feature is disabled.
#[inline]
#[must_use]
pub fn in_outer_rayon_worker() -> bool {
    #[cfg(feature = "rayon")]
    {
        rayon::current_thread_index().is_some() && !BATCH_ROOT.get()
    }
    #[cfg(not(feature = "rayon"))]
    {
        false
    }
}

/// Select an execution parallelism policy for a matrix multiplication $C_{m \times n} = A_{m \times k} B_{k \times n}$
/// using `u128` FLOP thresholds and the outer-Rayon nesting guard.
///
/// Returns [`Par::Seq`] when the optional `rayon` feature is disabled, when already running
/// inside an outer Rayon worker thread, or when `min(m, n) < 64` or `m * k * n < 32_000_000`.
#[inline]
#[must_use]
pub fn auto_gemm_par(m: usize, k: usize, n: usize) -> Par {
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (m, k, n);
        Par::Seq
    }
    #[cfg(feature = "rayon")]
    {
        if in_outer_rayon_worker() {
            return Par::Seq;
        }
        let work = (m as u128)
            .saturating_mul(k as u128)
            .saturating_mul(n as u128);
        if m.min(n) < 64 || work < 32_000_000 {
            Par::Seq
        } else {
            Par::Auto
        }
    }
}

/// Select an execution parallelism policy for a dense $m \times n$ matrix factorization
/// (Cholesky, LU, QR, SVD, SymEig) using `u128` work thresholds and the outer-Rayon nesting guard.
///
/// Returns [`Par::Seq`] when the optional `rayon` feature is disabled, when already running
/// inside an outer Rayon worker thread, or when `min(m, n) < 128` or `m * n * min(m, n) < 16_000_000`.
#[inline]
#[must_use]
pub fn auto_factor_par(m: usize, n: usize) -> Par {
    #[cfg(not(feature = "rayon"))]
    {
        let _ = (m, n);
        Par::Seq
    }
    #[cfg(feature = "rayon")]
    {
        if in_outer_rayon_worker() {
            return Par::Seq;
        }
        let k = m.min(n);
        let work = (m as u128)
            .saturating_mul(n as u128)
            .saturating_mul(k as u128);
        if k < 128 || work < 16_000_000 {
            Par::Seq
        } else {
            Par::Auto
        }
    }
}

/// Dispatch `f(start, end)` across deterministic balanced chunks partitioning `0..total`
/// according to `par`, without requiring downstream kernels to gate on `#[cfg(feature = "rayon")]`.
///
/// [`Par::with_batch`] accepts a sequence of chunked operations. Pass the
/// batch token to reuse its pool entry. The callback still runs under the
/// outer-worker guard, including on the worker that entered the batch.
///
/// - When `total == 0`, returns immediately without calling `f`.
/// - When `par` is [`Par::Seq`] or [`Par::Threads(0 | 1)`], when `total <= min_chunk.max(1)`,
///   when the `rayon` feature is disabled, or when called inside an outer Rayon worker thread,
///   executes `f(0, total)` sequentially on the calling thread.
/// - Otherwise partitions `0..total` into `parts = min(threads, ceil(total / min_chunk.max(1)))`
///   balanced contiguous ranges and executes them via Rayon.
pub fn execute_chunks<'exec>(
    par: impl Into<Execution<'exec>>,
    total: usize,
    min_chunk: usize,
    f: impl Fn(usize, usize) + Sync,
) {
    if total == 0 {
        return;
    }
    let par = par.into();
    let chunk = min_chunk.max(1);
    if matches!(par.par, Par::Seq | Par::Threads(0 | 1)) || total <= chunk {
        f(0, total);
        return;
    }

    #[cfg(not(feature = "rayon"))]
    {
        f(0, total);
    }

    #[cfg(feature = "rayon")]
    {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};

        let parts = par.partition_budget().min(total.div_ceil(chunk));
        if parts <= 1 {
            f(0, total);
            return;
        }
        let base = total / parts;
        let rem = total % parts;
        let _guard = BatchGuard::set(false);
        (0..parts).into_par_iter().for_each(|idx| {
            let start = idx * base + idx.min(rem);
            let end = start + base + usize::from(idx < rem);
            f(start, end);
        });
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering};

    use super::{
        Par, ParallelExecutor, SeqExecutor, auto_factor_par, auto_gemm_par, execute_chunks,
        in_outer_rayon_worker,
    };

    #[test]
    fn seq_executor_and_execute_chunks_cover_exact_partition() {
        let calls = AtomicUsize::new(0);
        SeqExecutor.par_for_each_chunk(0, 4, &|_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let sum = AtomicUsize::new(0);
        SeqExecutor.par_for_each_chunk(10, 3, &|start, end| {
            assert_eq!((start, end), (0, 10));
            for i in start..end {
                sum.fetch_add(i, Ordering::Relaxed);
            }
        });
        assert_eq!(sum.load(Ordering::Relaxed), 45);

        // Test execute_chunks across all Par policies and edge totals.
        for par in [
            Par::Seq,
            Par::Auto,
            Par::Threads(0),
            Par::Threads(1),
            Par::Threads(4),
        ] {
            let empty_calls = AtomicUsize::new(0);
            execute_chunks(par, 0, 1, |_, _| {
                empty_calls.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(empty_calls.load(Ordering::Relaxed), 0);

            for total in [1_usize, 7, 100, 1025] {
                let hits: Vec<AtomicUsize> = (0..total).map(|_| AtomicUsize::new(0)).collect();
                execute_chunks(par, total, 16, |start, end| {
                    assert!(start < end && end <= total);
                    for slot in &hits[start..end] {
                        slot.fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(hits.iter().all(|c| c.load(Ordering::Relaxed) == 1));
            }
        }
    }

    #[test]
    fn partition_budget_matches_execution_and_collapses_in_workers() {
        for par in [
            Par::Seq,
            Par::Auto,
            Par::Threads(0),
            Par::Threads(1),
            Par::Threads(7),
        ] {
            let calls = AtomicUsize::new(0);
            let budget = par.partition_budget();
            assert!(budget >= 1);
            execute_chunks(par, 32, 1, |_, _| {
                calls.fetch_add(1, Ordering::Relaxed);
                if in_outer_rayon_worker() {
                    assert_eq!(Par::Auto.partition_budget(), 1);
                    assert_eq!(Par::Threads(7).partition_budget(), 1);
                }
            });
            assert_eq!(calls.load(Ordering::Relaxed), budget.min(32));
        }
        #[cfg(feature = "rayon")]
        assert_eq!(Par::Auto.partition_budget(), rayon::current_num_threads());
        #[cfg(not(feature = "rayon"))]
        assert_eq!(Par::Threads(7).partition_budget(), 1);
    }

    #[test]
    fn batch_reuses_budget_with_sequential_fallback() {
        for policy in [
            Par::Seq,
            Par::Threads(0),
            Par::Threads(1),
            Par::Auto,
            Par::Threads(4),
        ] {
            let expected = policy.partition_budget();
            let calls = AtomicUsize::new(0);
            policy.with_batch(|batch| {
                assert_eq!(batch.partition_budget(), expected);
                execute_chunks(batch, 0, 1, |_, _| panic!("unexpected empty chunk"));
                execute_chunks(batch, 17, 2, |start, end| {
                    assert!(end > start && end <= 17);
                    calls.fetch_add(1, Ordering::Relaxed);
                });
            });
            assert_eq!(calls.load(Ordering::Relaxed), expected.min(9));
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn batch_guard_survives_user_tasks_nested_batches_and_unwinding() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        const POLICY: Par = Par::Threads(4);
        fn guarded() {
            assert!(in_outer_rayon_worker());
            assert_eq!(POLICY.partition_budget(), 1);
            assert_eq!(auto_gemm_par(512, 512, 512), Par::Seq);
            assert_eq!(auto_factor_par(512, 512), Par::Seq);
        }
        rayon::join(
            || {
                POLICY.with_batch(|inner| {
                    guarded();
                    assert_eq!(inner.partition_budget(), 1);
                })
            },
            guarded,
        );
        POLICY.with_batch(|batch| {
            guarded();
            rayon::join(guarded, guarded);
            POLICY.with_batch(|inner| assert_eq!(inner.partition_budget(), 1));
            assert!(catch_unwind(AssertUnwindSafe(|| batch.run(|_| panic!("kernel")))).is_err());
            guarded();
            assert!(
                catch_unwind(AssertUnwindSafe(|| batch.run(|p| {
                    assert_eq!(p.partition_budget(), 4);
                    execute_chunks(p, 16, 1, |i, j| {
                        guarded();
                        assert_eq!(j - i, 4);
                        assert_ne!(i, 0, "worker");
                    });
                })))
                .is_err()
            );
            guarded();
            execute_chunks(batch, 16, 1, |i, j| {
                guarded();
                assert_eq!(j - i, 4);
            });
            guarded();
            assert_eq!(batch.partition_budget(), 4);
        });
    }

    #[test]
    fn custom_executor_trait_is_object_safe() {
        struct ChunkedExecutor;
        impl ParallelExecutor for ChunkedExecutor {
            fn par_for_each_chunk(
                &self,
                total: usize,
                min_chunk: usize,
                f: &(dyn Fn(usize, usize) + Sync),
            ) {
                let step = min_chunk.max(1);
                let mut start = 0;
                while start < total {
                    let end = start.saturating_add(step).min(total);
                    f(start, end);
                    start = end;
                }
            }
        }

        let exec: &dyn ParallelExecutor = &ChunkedExecutor;
        let count = AtomicUsize::new(0);
        exec.par_for_each_chunk(10, 3, &|start, end| {
            count.fetch_add(end - start, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn auto_thresholds_and_outer_rayon_guard() {
        assert!(!in_outer_rayon_worker());
        assert_eq!(auto_gemm_par(0, 1024, 1024), Par::Seq);
        assert_eq!(auto_gemm_par(32, 10_000, 32), Par::Seq);
        assert_eq!(auto_gemm_par(64, 64, 64), Par::Seq);
        assert_eq!(auto_factor_par(64, 64), Par::Seq);
        assert_eq!(auto_factor_par(128, 128), Par::Seq);

        #[cfg(not(feature = "rayon"))]
        {
            assert_eq!(auto_gemm_par(512, 512, 512), Par::Seq);
            assert_eq!(auto_factor_par(512, 512), Par::Seq);
        }

        #[cfg(feature = "rayon")]
        {
            assert_eq!(auto_gemm_par(512, 512, 512), Par::Auto);
            assert_eq!(auto_factor_par(512, 512), Par::Auto);
            // Overflow-safe u128 product handles huge dimensions without wraparound.
            assert_eq!(auto_gemm_par(usize::MAX, usize::MAX, usize::MAX), Par::Auto);
            assert_eq!(auto_factor_par(usize::MAX, usize::MAX), Par::Auto);

            // Outer Rayon nesting guard forces Seq inside a Rayon worker.
            let (inside, gemm_in, factor_in) = rayon::join(
                || {
                    (
                        in_outer_rayon_worker(),
                        auto_gemm_par(1024, 1024, 1024),
                        auto_factor_par(1024, 1024),
                    )
                },
                || (),
            )
            .0;
            assert!(inside);
            assert_eq!(gemm_in, Par::Seq);
            assert_eq!(factor_in, Par::Seq);
        }
    }
}
