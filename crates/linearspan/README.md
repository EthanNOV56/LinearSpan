# LinearSpan

Pure-Rust numerical linear algebra built for zero-copy dual-layout workloads,
zero-allocation hot loops, extreme-scale numerical accuracy, and deterministic execution.

```rust
use linearspan::l2_norm;

assert_eq!(l2_norm(&[3.0, -4.0]), 5.0);
assert!(l2_norm(&[3e200, 4e200]).is_finite());
```

Licensed under either the MIT license or the Apache License, Version 2.0,
at your option.
