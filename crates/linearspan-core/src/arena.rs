//! Cache-line aligned heap buffers and zero-allocation reusable bump scratch arenas.
//!
//! - [`AlignedVec`] provides a fallible, strict-provenance contiguous vector aligned to a
//!   compile-time power-of-two byte boundary (`64` bytes by default for AVX2 / AVX-512 / NEON
//!   and cache-line alignment).
//! - [`Workspace`] and [`WorkspaceFrame`] provide a safe, 64-byte aligned scoped linear bump
//!   arena for `f64`, `f32`, `i64`, `i32`, `usize`, `u64`, `u32`, `u16`, and `u8` temporary
//!   slices that grows to high-water mark during warm-up and performs strictly `0` heap
//!   allocations inside hot loops.

mod aligned_vec;
mod tls;
mod workspace;

pub use aligned_vec::{AlignedVec, WorkspaceScalar, Zeroable};
#[doc(hidden)]
pub use tls::{MAX_TLS_WORKSPACE_BYTES, with_tls_workspace};
pub use workspace::{Workspace, WorkspaceFrame};
