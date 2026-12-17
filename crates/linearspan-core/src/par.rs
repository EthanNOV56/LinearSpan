//! Parallelism and deterministic execution policies.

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
