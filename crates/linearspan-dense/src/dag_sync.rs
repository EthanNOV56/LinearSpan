//! Portable zero-allocation synchronization, critical-path thread capping, and online
//! fast-core steering primitives shared across dense panel-DAG solvers (`Cholesky`, `LU`,
//! and `SymEig`).

use std::sync::{
    Condvar, Mutex,
    atomic::{AtomicUsize, Ordering, fence},
};
use std::time::Duration;

use linearspan_core::Par;

/// Hard upper bound on persistent worker slots in dense panel-DAG schedulers.
pub(crate) const MAX_DAG_WORKERS: usize = 32;

/// Phase 1: 32 exponential user-space pause steps (`1, 2, 4, 8, 16, ..., 16` = 463 `spin_loop()`
/// hints, ~4–12 us on x86_64, ~1–3 us on aarch64; 0 syscalls, 16x reduced MESI snoop rate).
const SPIN_STEPS: u32 = 32;

/// Phase 2: 8 cooperative scheduler yields (~4–10 us; hands off vCPU under VM oversubscription
/// without entering an unbounded `sched_yield` syscall storm on hybrid P+E cores).
const YIELD_STEPS: u32 = 8;

/// Phase 3 safety fallback poll interval while parked in OS kernel wait queue (<0.2% CPU).
const PARK_FALLBACK_TIMEOUT: Duration = Duration::from_micros(250);

/// Stack-allocated zero-allocation multi-phase wake signal for panel-DAG workers.
///
/// Fast path (`parked == 0`) executes 1 atomic `epoch` bump, 1 `SeqCst` fence, and 1 atomic
/// load of `parked` with zero mutex locks, zero syscalls, and zero heap allocations.
pub(crate) struct DagSignal {
    epoch: AtomicUsize,
    parked: AtomicUsize,
    generation: Mutex<usize>,
    cvar: Condvar,
}

struct ParkedGuard<'a>(&'a AtomicUsize);

impl Drop for ParkedGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl DagSignal {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            epoch: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            generation: Mutex::new(0),
            cvar: Condvar::new(),
        }
    }

    /// Observe the current monotonic notification epoch (`Acquire`) before scanning DAG state.
    #[inline]
    pub(crate) fn epoch(&self) -> usize {
        self.epoch.load(Ordering::Acquire)
    }

    /// Advance the epoch and wake all parked waiters after a `Release`/`AcqRel` DAG state update.
    ///
    /// Fast path (`parked == 0`): 1 `AcqRel` increment + 1 `SeqCst` fence + 1 `SeqCst` load —
    /// 0 locks, 0 syscalls, 0 heap allocations.
    #[inline]
    pub(crate) fn notify_all(&self) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        fence(Ordering::SeqCst);
        if self.parked.load(Ordering::SeqCst) != 0 {
            self.notify_slow();
        }
    }

    #[cold]
    fn notify_slow(&self) {
        let mut g = self.generation.lock().unwrap_or_else(|e| e.into_inner());
        *g = g.wrapping_add(1);
        drop(g);
        self.cvar.notify_all();
    }

    /// Park in the OS kernel wait queue until `ready()` holds or a new notification arrives.
    ///
    /// Uses a Dekker `SeqCst` fence pair against [`Self::notify_all`] to guarantee zero lost
    /// wakeups on both x86_64 and weakly-ordered aarch64 without heap allocation.
    #[cold]
    pub(crate) fn park_until(&self, mut ready: impl FnMut() -> bool) {
        self.parked.fetch_add(1, Ordering::SeqCst);
        let _guard_parked = ParkedGuard(&self.parked);
        fence(Ordering::SeqCst);

        let mut g = self.generation.lock().unwrap_or_else(|e| e.into_inner());
        if ready() {
            return;
        }
        let observed = *g;
        while !ready() && *g == observed {
            g = self
                .cvar
                .wait_timeout(g, PARK_FALLBACK_TIMEOUT)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

/// Three-phase adaptive backoff for panel-DAG workers:
/// exponential user-space spin -> bounded cooperative yield -> OS kernel park via [`DagSignal`].
#[derive(Debug, Default)]
pub(crate) struct DagBackoff {
    steps: u32,
}

impl DagBackoff {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { steps: 0 }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.steps = 0;
    }

    /// Execute one bounded backoff step when no DAG work is currently claimable:
    /// - Phase 1 (`1..=32`): exponential `spin_loop()`;
    /// - Phase 2 (`33..=40`): `yield_now()`;
    /// - Phase 3 (`> 40`): zero-CPU kernel sleep via `signal.park_until(ready)`.
    #[inline]
    pub(crate) fn snooze(&mut self, signal: &DagSignal, ready: impl FnMut() -> bool) {
        self.steps = self.steps.saturating_add(1);
        if self.steps <= SPIN_STEPS {
            let pauses = 1_u32 << (self.steps - 1).min(4);
            for _ in 0..pauses {
                std::hint::spin_loop();
            }
        } else if self.steps <= SPIN_STEPS + YIELD_STEPS {
            std::thread::yield_now();
        } else {
            signal.park_until(ready);
        }
    }
}

/// Cap persistent DAG worker count to both the caller's [`Par`] budget and the active pool's
/// actual thread count, preventing unscheduled persistent workers from deadlocking on small pools.
#[inline]
pub(crate) fn pool_parallelism(par: Par) -> usize {
    let budget = par.partition_budget().min(MAX_DAG_WORKERS);
    if budget <= 1 {
        return 1;
    }
    // `Par::Auto.partition_budget()` queries `rayon::current_num_threads().max(1)` when
    // the `rayon` feature is active (and returns `1` otherwise or inside an outer worker).
    budget.min(Par::Auto.partition_budget())
}

#[inline]
pub(crate) fn dag_effective_workers_with_budget(
    budget: usize,
    dag_fmas: u128,
    crit_fmas: u128,
    min_fmas_per_worker: u128,
    max_slabs: usize,
) -> usize {
    let cap = budget.min(MAX_DAG_WORKERS).min(max_slabs);
    if cap <= 1 || crit_fmas == 0 {
        return 1;
    }
    if !cfg!(miri) && (dag_fmas < 2 * crit_fmas || dag_fmas < 2 * min_fmas_per_worker) {
        return 1;
    }
    let t_span = if cfg!(miri) {
        MAX_DAG_WORKERS
    } else {
        ((2 * dag_fmas + crit_fmas) / (2 * crit_fmas)).min(MAX_DAG_WORKERS as u128) as usize
    };
    let t_work =
        ((dag_fmas / min_fmas_per_worker.max(1)).min(MAX_DAG_WORKERS as u128) as usize).max(2);
    cap.min(t_span).min(t_work).max(1)
}

/// Unified Brent critical-path and per-worker FMA amortization worker-count resolver.
#[inline]
pub(crate) fn dag_effective_workers(
    par: Par,
    dag_fmas: u128,
    crit_fmas: u128,
    min_fmas_per_worker: u128,
    max_slabs: usize,
) -> usize {
    dag_effective_workers_with_budget(
        pool_parallelism(par),
        dag_fmas,
        crit_fmas,
        min_fmas_per_worker,
        max_slabs,
    )
}

/// Online hardware-agnostic throughput tracker that steers slower/throttled peers (e.g. hybrid
/// E-cores or preempted vCPUs) toward bulk trailing slabs instead of the serialized critical path.
pub(crate) struct ThroughputTracker {
    max_units: AtomicUsize,
}

impl ThroughputTracker {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            max_units: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(crate) fn record(&self, local_units: &mut usize, add_units: usize) {
        *local_units = local_units.saturating_add(add_units);
        self.max_units.fetch_max(*local_units, Ordering::Relaxed);
    }

    /// True iff this worker has completed less than half the work of the fastest peer
    /// (beyond a startup margin), indicating an E-core or throttled thread.
    #[inline]
    pub(crate) fn is_trailing_peer(&self, local_units: usize, margin_units: usize) -> bool {
        2 * local_units.saturating_add(margin_units) < self.max_units.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::{
        DagBackoff, DagSignal, MAX_DAG_WORKERS, ThroughputTracker,
        dag_effective_workers_with_budget,
    };

    #[test]
    fn delayed_producer_parks_and_wakes_all_waiters_across_50_epochs() {
        const WAITERS: usize = 7;
        const EPOCHS: usize = 50;

        let signal = DagSignal::new();
        let stage = AtomicUsize::new(0);
        let done_count = AtomicUsize::new(0);
        let done_sig = DagSignal::new();

        std::thread::scope(|s| {
            for _ in 0..WAITERS {
                s.spawn(|| {
                    let mut backoff = DagBackoff::new();
                    for ep in 1..=EPOCHS {
                        while stage.load(Ordering::Acquire) < ep {
                            backoff.snooze(&signal, || stage.load(Ordering::Acquire) >= ep);
                        }
                        backoff.reset();
                        if done_count.fetch_add(1, Ordering::AcqRel) + 1 == ep * WAITERS {
                            done_sig.notify_all();
                        }
                    }
                });
            }

            let mut p_backoff = DagBackoff::new();
            for ep in 1..=EPOCHS {
                // 2 ms delay forces all 7 waiters through Phase 1 -> Phase 2 -> Phase 3 kernel park.
                std::thread::sleep(Duration::from_millis(2));
                stage.store(ep, Ordering::Release);
                signal.notify_all();
                let target = ep * WAITERS;
                while done_count.load(Ordering::Acquire) < target {
                    p_backoff.snooze(&done_sig, || done_count.load(Ordering::Acquire) >= target);
                }
                p_backoff.reset();
            }
        });

        assert_eq!(done_count.load(Ordering::Acquire), EPOCHS * WAITERS);
    }

    #[test]
    fn oversubscribed_16_thread_lost_wakeup_race_stress() {
        const TOTAL_THREADS: usize = 16;
        const WAITERS: usize = TOTAL_THREADS - 1;
        const EPOCHS: usize = 500;

        let signal = DagSignal::new();
        let stage = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);
        let prod_sig = DagSignal::new();

        std::thread::scope(|s| {
            let (signal, stage, completed, prod_sig) = (&signal, &stage, &completed, &prod_sig);
            for tid in 0..WAITERS {
                s.spawn(move || {
                    let mut rng = 0x9E37_79B9_7F4A_7C15_u64 ^ ((tid as u64 + 1) * 0xBF58_476D);
                    let mut backoff = DagBackoff::new();
                    for ep in 1..=EPOCHS {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let spins = (rng % 200) as usize;
                        for _ in 0..spins {
                            std::hint::spin_loop();
                        }
                        loop {
                            let seen = signal.epoch();
                            if stage.load(Ordering::Acquire) >= ep {
                                break;
                            }
                            backoff.snooze(signal, || signal.epoch() != seen);
                        }
                        backoff.reset();
                        if completed.fetch_add(1, Ordering::AcqRel) + 1 == ep * WAITERS {
                            prod_sig.notify_all();
                        }
                    }
                });
            }

            let mut rng = 0xD1B5_4A32_D192_ED03_u64;
            let mut p_backoff = DagBackoff::new();
            for ep in 1..=EPOCHS {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                for _ in 0..(rng % 200) {
                    std::hint::spin_loop();
                }
                stage.store(ep, Ordering::Release);
                signal.notify_all();
                let target = ep * WAITERS;
                loop {
                    let seen = prod_sig.epoch();
                    if completed.load(Ordering::Acquire) >= target {
                        break;
                    }
                    p_backoff.snooze(prod_sig, || prod_sig.epoch() != seen);
                }
                p_backoff.reset();
            }
        });

        assert_eq!(completed.load(Ordering::Acquire), EPOCHS * WAITERS);
    }

    #[test]
    fn dag_effective_workers_is_smoothly_monotone_with_unit_steps() {
        // Sweep both Cholesky-like (`W = (n^3 - trail^3)/6`, `S = 3/4 * nb * (n^2 - trail^2)`)
        // and LU-like (`W = n^3 / 3`, `S = 3/4 * nb * n^2`) curves across `n = 1..=2048`.
        for budget in [2_usize, 4, 8, 16, MAX_DAG_WORKERS] {
            let mut prev_chol = 1_usize;
            let mut prev_lu48 = 1_usize;
            let mut prev_lu96 = 1_usize;
            for n in 1..=2048_usize {
                let nb_c = 48_usize;
                let trail_c = 3 * nb_c;
                let w_chol = if n < 9 * nb_c {
                    1
                } else {
                    let nu = n as u128;
                    let tu = trail_c as u128;
                    dag_effective_workers_with_budget(
                        budget,
                        (nu.pow(3) - tu.pow(3)) / 6,
                        3 * (nb_c as u128) * (nu.pow(2) - tu.pow(2)) / 4,
                        4_000_000,
                        ((n - trail_c) / 24).max(2),
                    )
                };
                assert!(
                    w_chol >= prev_chol && w_chol - prev_chol <= 1,
                    "Cholesky worker jump at budget={budget}, n={n}: {prev_chol} -> {w_chol}"
                );
                prev_chol = w_chol;

                let nu = n as u128;
                let w_lu48 = if n <= 96 {
                    1
                } else {
                    dag_effective_workers_with_budget(
                        budget,
                        nu.pow(3) / 3,
                        3 * 48_u128 * nu.pow(2) / 4,
                        2_000_000,
                        n.div_ceil(48).saturating_sub(1),
                    )
                };
                assert!(
                    w_lu48 >= prev_lu48 && w_lu48 - prev_lu48 <= 1,
                    "LU(48) worker jump at budget={budget}, n={n}: {prev_lu48} -> {w_lu48}"
                );
                prev_lu48 = w_lu48;

                let w_lu96 = if n <= 96 {
                    1
                } else {
                    dag_effective_workers_with_budget(
                        budget,
                        nu.pow(3) / 3,
                        3 * 96_u128 * nu.pow(2) / 4,
                        2_000_000,
                        n.div_ceil(96).saturating_sub(1),
                    )
                };
                assert!(
                    w_lu96 >= prev_lu96 && w_lu96 - prev_lu96 <= 1,
                    "LU(96) worker jump at budget={budget}, n={n}: {prev_lu96} -> {w_lu96}"
                );
                prev_lu96 = w_lu96;
            }
        }
    }

    #[test]
    fn throughput_tracker_identifies_trailing_peer_beyond_margin() {
        let tracker = ThroughputTracker::new();
        let mut fast = 0_usize;
        let mut slow = 0_usize;
        let margin = 96_usize;

        tracker.record(&mut fast, 120);
        tracker.record(&mut slow, 48);
        assert!(!tracker.is_trailing_peer(fast, margin));
        assert!(!tracker.is_trailing_peer(slow, margin));

        tracker.record(&mut fast, 300);
        assert!(!tracker.is_trailing_peer(fast, margin));
        // `2 * (48 + 96) = 288 < 420` -> flagged as trailing peer.
        assert!(tracker.is_trailing_peer(slow, margin));
    }
}
