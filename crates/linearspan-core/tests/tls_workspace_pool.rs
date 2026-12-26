//! Integration tests for the shared bounded thread-local [`Workspace`] pool
//! (`linearspan_core::arena::with_tls_workspace`), covering `16 MiB` retention/eviction bounds,
//! multi-level re-entrancy fallback, unwind/error `Drop` safety, and multi-thread TLS isolation.

#![allow(
    unused_crate_dependencies,
    reason = "Optional library features (`rayon`, `serde`) are exercised in library unit tests rather than this TLS pool test."
)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread;

use linearspan_core::arena::{MAX_TLS_WORKSPACE_BYTES, with_tls_workspace};
use linearspan_core::{Error, Result, Workspace};

#[test]
fn tls_pool_enforces_16_mib_cap_across_normal_and_error_exits() {
    assert_eq!(MAX_TLS_WORKSPACE_BYTES, 16 * 1024 * 1024);

    with_tls_workspace(|ws| {
        *ws = Workspace::new();
    });

    // 1. Fallible `Err` return within cap preserves the warmed arena for the next caller.
    let res: Result<()> = with_tls_workspace(|ws| {
        let (slice, _) = ws.try_alloc_zeroed::<f64>(512)?;
        slice[511] = 19.0;
        Err(Error::InvalidInput {
            detail: String::from("synthetic solver validation error"),
        })
    });
    assert!(res.is_err());

    let retained = with_tls_workspace(|ws| ws.capacity_bytes());
    assert!((4096..=MAX_TLS_WORKSPACE_BYTES).contains(&retained));

    // 2. Fallible `Err` return after exceeding `MAX_TLS_WORKSPACE_BYTES` releases immediately.
    let over_err: Result<()> = with_tls_workspace(|ws| {
        ws.preallocate(MAX_TLS_WORKSPACE_BYTES + 64)?;
        Err(Error::InvalidInput {
            detail: String::from("synthetic oversize error"),
        })
    });
    assert!(over_err.is_err());
    assert_eq!(with_tls_workspace(|ws| ws.capacity_bytes()), 0);
}

#[test]
fn tls_pool_isolates_per_thread_arenas_reentrancy_and_unwind_across_4_threads() {
    thread::scope(|s| {
        let handles: Vec<_> = (0..4_u64)
            .map(|tid| {
                s.spawn(move || {
                    assert_eq!(with_tls_workspace(|ws| ws.capacity_bytes()), 0);

                    // Warm per-thread arena and verify 64-byte alignment + re-entrancy isolation.
                    let warm = with_tls_workspace(|outer| {
                        let (a, _) = outer.try_alloc_zeroed::<u64>(64).unwrap();
                        assert_eq!(a.as_ptr().addr() % 64, 0);
                        a.fill(0xA000 + tid);

                        let inner_tag = with_tls_workspace(|inner| {
                            assert_eq!(inner.capacity_bytes(), 0);
                            let (b, _) = inner.try_alloc_zeroed::<u64>(32).unwrap();
                            assert_eq!(b.as_ptr().addr() % 64, 0);
                            assert_ne!(b.as_ptr().addr(), a.as_ptr().addr());
                            b.fill(0xB000 + tid);
                            b[31]
                        });
                        assert_eq!(inner_tag, 0xB000 + tid);
                        assert!(a.iter().all(|&x| x == 0xA000 + tid));
                        outer.capacity_bytes()
                    });
                    assert!((512..=MAX_TLS_WORKSPACE_BYTES).contains(&warm));

                    // Unwind on one thread resets cleanly without poisoning its `RefCell`.
                    let unwound = catch_unwind(AssertUnwindSafe(|| {
                        with_tls_workspace(|ws| {
                            if tid % 2 == 1 {
                                ws.preallocate(MAX_TLS_WORKSPACE_BYTES + 128).unwrap();
                            }
                            panic!("worker unwind");
                        });
                    }));
                    assert!(unwound.is_err());

                    let post_unwind_cap = with_tls_workspace(|ws| ws.capacity_bytes());
                    if tid % 2 == 1 {
                        assert_eq!(post_unwind_cap, 0);
                    } else {
                        assert_eq!(post_unwind_cap, warm);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    });
}
