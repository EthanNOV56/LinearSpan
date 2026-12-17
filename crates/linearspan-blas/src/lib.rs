//! Layer-1 BLAS-1/2/3, Householder/Givens kernels, and quarantined SIMD microkernels
//! for LinearSpan.
//!
//! `linearspan-blas` enforces `#![deny(unsafe_code)]` at the crate root. Any SIMD microkernel
//! `unsafe` must live exclusively in allowlisted modules under `src/simd/` audited by
//! `tools/policy.toml`, paired with a 100% safe scalar oracle and verified under Miri.

#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

use linearspan_core::{Error, Result};

/// Compute the Euclidean inner product $\sum_i a_i b_i$ of two equal-length real slices.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] if `a.len() != b.len()`.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::DimensionMismatch {
            context: "dot product".to_owned(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(dot_scalar_4way(a, b))
}

#[inline]
fn dot_scalar_4way(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();

    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 = ca[0].mul_add(cb[0], s0);
        s1 = ca[1].mul_add(cb[1], s1);
        s2 = ca[2].mul_add(cb[2], s2);
        s3 = ca[3].mul_add(cb[3], s3);
    }

    let mut rem = 0.0_f64;
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        rem = x.mul_add(y, rem);
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

#[cfg(test)]
mod tests {
    use super::dot;
    use linearspan_core::Error;

    #[test]
    fn dot_matches_exact_values_and_checks_length() {
        assert_eq!(dot(&[], &[]).unwrap(), 0.0);
        assert_eq!(
            dot(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.0, -1.0, 0.5, 3.0, 1.0]).unwrap(),
            18.5
        );
        assert!(matches!(
            dot(&[1.0, 2.0], &[1.0]),
            Err(Error::DimensionMismatch {
                expected: 2,
                actual: 1,
                ..
            })
        ));
    }
}
