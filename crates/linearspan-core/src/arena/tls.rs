//! Shared bounded thread-local [`Workspace`] scratch pool for owned-output solvers.

use core::cell::RefCell;

use super::Workspace;

/// Maximum per-thread [`Workspace`] capacity (`16 MiB`) retained across calls to
/// [`with_tls_workspace`]; larger one-off allocations are released back to the system
/// allocator automatically on scope exit.
#[doc(hidden)]
pub const MAX_TLS_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

/// Borrows the current thread's shared bounded [`Workspace`] scratch pool for internal
/// owned-output solver entry points across workspace crates.
///
/// - **Re-entrancy safe:** If the thread-local [`Workspace`] is already borrowed on the
///   current call stack (e.g., nested solver invocation or user callback), falls back cleanly
///   to a fresh stack-local [`Workspace::new`] without panicking.
/// - **Bounded & unwind-safe:** An RAII `Drop` guard resets the workspace on normal return or
///   panic unwind, and immediately replaces it with [`Workspace::new`] whenever
///   `capacity_bytes() > MAX_TLS_WORKSPACE_BYTES` (`16 MiB`).
#[doc(hidden)]
#[inline]
pub fn with_tls_workspace<R>(f: impl FnOnce(&mut Workspace) -> R) -> R {
    std::thread_local! {
        static CACHE: RefCell<Workspace> = const { RefCell::new(Workspace::new()) };
    }
    struct Reset<'a>(&'a mut Workspace);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            if self.0.capacity_bytes() > MAX_TLS_WORKSPACE_BYTES {
                *self.0 = Workspace::new();
            } else {
                self.0.reset();
            }
        }
    }
    CACHE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.reset();
            let clean = Reset(&mut guard);
            f(clean.0)
        } else {
            let mut fallback = Workspace::new();
            f(&mut fallback)
        }
    })
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::{MAX_TLS_WORKSPACE_BYTES, with_tls_workspace};
    use crate::Workspace;

    #[test]
    fn tls_workspace_reuses_within_cap_and_trims_above_cap() {
        // Reset thread-local state to a known baseline first.
        with_tls_workspace(|ws| {
            *ws = Workspace::new();
        });

        let warm_cap = with_tls_workspace(|ws| {
            assert_eq!(ws.capacity_bytes(), 0);
            let (buf, _) = ws.try_alloc_zeroed::<f64>(128).unwrap();
            assert_eq!(buf.as_ptr().addr() % 64, 0);
            buf[0] = 3.5;
            buf[127] = -7.25;
            ws.capacity_bytes()
        });
        assert!((1024..=MAX_TLS_WORKSPACE_BYTES).contains(&warm_cap));

        // Subsequent call reuses the exact same capacity without reallocating.
        let (reused_cap, ptr_ok) = with_tls_workspace(|ws| {
            let cap_before = ws.capacity_bytes();
            let (buf, _) = ws.try_alloc::<f64>(64).unwrap();
            (cap_before, buf.as_ptr().addr() % 64 == 0)
        });
        assert_eq!(reused_cap, warm_cap);
        assert!(ptr_ok);

        // Stepping from `(8 MiB, 16 MiB]` to another request `<= 16 MiB` clamps cleanly to
        // `MAX_TLS_WORKSPACE_BYTES` rather than overshooting via 2x doubling and thrashing.
        if !cfg!(miri) {
            let ten_mib = 10 * 1024 * 1024;
            let thirteen_mib = 13 * 1024 * 1024;
            with_tls_workspace(|ws| {
                *ws = Workspace::new();
                ws.preallocate(ten_mib).unwrap();
                assert_eq!(ws.capacity_bytes(), ten_mib);
            });
            let promoted_cap = with_tls_workspace(|ws| {
                assert_eq!(ws.capacity_bytes(), ten_mib);
                ws.preallocate(thirteen_mib).unwrap();
                ws.capacity_bytes()
            });
            assert_eq!(promoted_cap, MAX_TLS_WORKSPACE_BYTES);
            with_tls_workspace(|ws| {
                assert_eq!(ws.capacity_bytes(), MAX_TLS_WORKSPACE_BYTES);
            });
        }

        // Exact `MAX_TLS_WORKSPACE_BYTES` is retained across scope exit.
        with_tls_workspace(|ws| {
            ws.preallocate(MAX_TLS_WORKSPACE_BYTES).unwrap();
            assert_eq!(ws.capacity_bytes(), MAX_TLS_WORKSPACE_BYTES);
        });
        with_tls_workspace(|ws| {
            assert_eq!(ws.capacity_bytes(), MAX_TLS_WORKSPACE_BYTES);
        });

        // `MAX_TLS_WORKSPACE_BYTES + 64` exceeds the cap and is immediately released on exit.
        with_tls_workspace(|ws| {
            ws.preallocate(MAX_TLS_WORKSPACE_BYTES + 64).unwrap();
            assert!(ws.capacity_bytes() > MAX_TLS_WORKSPACE_BYTES);
        });
        with_tls_workspace(|ws| {
            assert_eq!(ws.capacity_bytes(), 0);
        });
    }

    #[test]
    fn tls_workspace_reentrant_nested_calls_use_disjoint_fallback_arenas() {
        with_tls_workspace(|outer| {
            let (outer_slice, _) = outer.try_alloc_zeroed::<u64>(16).unwrap();
            assert_eq!(outer_slice.as_ptr().addr() % 64, 0);
            for (i, slot) in outer_slice.iter_mut().enumerate() {
                *slot = 0x1111_0000_0000_0000_u64 | (i as u64);
            }
            let outer_addr = outer_slice.as_ptr().addr();

            // Nested 2nd- and 3rd-level borrows must not panic and must never alias `outer_slice`.
            let inner_sum = with_tls_workspace(|mid| {
                assert_eq!(mid.capacity_bytes(), 0);
                let (mid_slice, _) = mid.try_alloc_zeroed::<u64>(16).unwrap();
                assert_ne!(mid_slice.as_ptr().addr(), outer_addr);
                mid_slice.fill(7);

                let deep = with_tls_workspace(|leaf| {
                    assert_eq!(leaf.capacity_bytes(), 0);
                    let (leaf_slice, _) = leaf.try_alloc_zeroed::<u64>(8).unwrap();
                    assert_ne!(leaf_slice.as_ptr().addr(), outer_addr);
                    assert_ne!(leaf_slice.as_ptr().addr(), mid_slice.as_ptr().addr());
                    leaf_slice.fill(5);
                    leaf_slice.iter().sum::<u64>()
                });
                assert_eq!(mid_slice, &[7_u64; 16]);
                deep + mid_slice.iter().sum::<u64>()
            });
            assert_eq!(inner_sum, 8 * 5 + 16 * 7);

            for (i, &val) in outer_slice.iter().enumerate() {
                assert_eq!(val, 0x1111_0000_0000_0000_u64 | (i as u64));
            }
        });
    }

    #[test]
    fn tls_workspace_drop_guard_resets_and_trims_across_panic_unwind() {
        with_tls_workspace(|ws| {
            *ws = Workspace::new();
        });

        // 1. Panic within cap retains warmed capacity and releases the `RefCell` borrow cleanly.
        let res_within = catch_unwind(AssertUnwindSafe(|| {
            with_tls_workspace(|ws| {
                let (buf, _) = ws.try_alloc_zeroed::<f64>(32).unwrap();
                buf[0] = 42.0;
                panic!("simulated unwind within cap");
            });
        }));
        assert!(res_within.is_err());

        with_tls_workspace(|ws| {
            assert!((256..=MAX_TLS_WORKSPACE_BYTES).contains(&ws.capacity_bytes()));
            let (buf, _) = ws.try_alloc_zeroed::<f64>(32).unwrap();
            assert_eq!(buf[0], 0.0);
        });

        // 2. Panic after growing beyond `MAX_TLS_WORKSPACE_BYTES` still trims back to `0` bytes.
        let res_over = catch_unwind(AssertUnwindSafe(|| {
            with_tls_workspace(|ws| {
                ws.preallocate(MAX_TLS_WORKSPACE_BYTES + 64).unwrap();
                panic!("simulated unwind above cap");
            });
        }));
        assert!(res_over.is_err());

        with_tls_workspace(|ws| {
            assert_eq!(ws.capacity_bytes(), 0);
        });
    }
}
