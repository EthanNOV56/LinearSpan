//! Overflow/underflow-safe Givens plane rotations (LAPACK `dlartg`-equivalent) and
//! layout-aware row/column application kernels.

use linearspan_core::{Error, MatMut, Result, exact_pow2_scale, l2_norm};

use crate::blas1::with_fma;

const fn pow2_f64(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

const SAFE_HI: f64 = pow2_f64(400);
const SAFE_LO: f64 = pow2_f64(-400);
const BOUNDARY_HI: f64 = pow2_f64(1020);

/// Compute an overflow- and underflow-safe Givens plane rotation `(c, s, r)` (LAPACK
/// `dlartg`-equivalent) satisfying:
///
/// $$\begin{bmatrix} c & s \\ -s & c \end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix}
/// = \begin{bmatrix} r \\ 0 \end{bmatrix}, \quad c^2 + s^2 = 1.$$
///
/// Handles the full finite IEEE-754 `f64` exponent range (from subnormals `f64::from_bits(1)`
/// through `f64::MAX`, including mismatched scales such as `(1e150, 1e-150)`) via exact
/// power-of-two rescaling ([`exact_pow2_scale`]) with zero mantissa distortion:
///
/// - When `b == 0.0`, returns `(1.0, 0.0, a)`.
/// - When `a == 0.0`, returns `(0.0, b.signum(), b.abs())`.
/// - Otherwise `c >= 0.0` and `r` carries the sign of `a` (`r = copysign(hypot(a, b), a)`).
#[must_use]
#[inline(always)]
pub fn givens_rotation(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        return (1.0, 0.0, a);
    }
    if a == 0.0 {
        return (0.0, b.signum(), b.abs());
    }
    if !a.is_finite() || !b.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let fa = a.abs();
    let fb = b.abs();
    let scale = fa.max(fb);

    if (SAFE_LO..=SAFE_HI).contains(&scale) {
        // Both numerators have already passed the zero checks.
        // Applying the sign to the common divisor leaves both rounded
        // quotients unchanged and avoids a data-dependent sign branch.
        let r = a.mul_add(a, b * b).sqrt().copysign(a);
        return (a / r, b / r, r);
    }

    scaled_rotation(a, b, scale)
}

#[cold]
fn scaled_rotation(a: f64, b: f64, scale: f64) -> (f64, f64, f64) {
    // Exact power-of-two scale `u = 2^e` puts `max(|a / u|, |b / u|) in [1.0, 2.0)` for every
    // finite normal or subnormal `(a, b)` with zero mantissa rounding and without flushing
    // mismatched-scale ratios like `(1e150, 1e-150)`.
    let u = exact_pow2_scale(scale);
    let sa = a / u;
    let sb = b / u;
    let d_scaled = sa.mul_add(sa, sb * sb).sqrt();

    let (c, s, mut r) = if a >= 0.0 {
        (sa / d_scaled, sb / d_scaled, d_scaled * u)
    } else {
        ((-sa) / d_scaled, (-sb) / d_scaled, -(d_scaled * u))
    };

    // Exact boundary verification near `f64::MAX` so representable hypotenuses match `l2_norm`.
    if scale >= BOUNDARY_HI && (!r.is_finite() || r.abs() >= f64::MAX * (1.0 - 1e-12)) {
        let exact_d = l2_norm(&[a, b]);
        r = if a >= 0.0 { exact_d } else { -exact_d };
    }
    (c, s, r)
}

/// Apply Givens rotation $G = \begin{bmatrix} c & s \\ -s & c \end{bmatrix}$ from the left to
/// distinct rows `(i, j)` of `a` in place:
///
/// $$\begin{aligned}
/// a_{i, k}' &= c \, a_{i, k} + s \, a_{j, k}, \\
/// a_{j, k}' &= c \, a_{j, k} - s \, a_{i, k}
/// \end{aligned}$$
///
/// for every column $k \in [0, \text{ncols})$. Uses a contiguous slice fast path for
/// row-major views and performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `i >= a.nrows()`, `j >= a.nrows()`, or `i == j`.
#[inline(always)]
pub fn apply_givens_rows(mut a: MatMut<'_, f64>, i: usize, j: usize, c: f64, s: f64) -> Result<()> {
    let nrows = a.nrows();
    if i >= nrows || j >= nrows {
        return Err(Error::InvalidInput {
            detail: format!("apply_givens_rows indices ({i}, {j}) out of bounds for nrows={nrows}"),
        });
    }
    if i == j {
        return Err(Error::InvalidInput {
            detail: format!("apply_givens_rows requires distinct row indices, got i == j == {i}"),
        });
    }
    let ncols = a.ncols();
    if ncols == 0 || (c == 1.0 && s == 0.0) {
        return Ok(());
    }

    let (lo, hi) = (i.min(j), i.max(j));
    if let Some(data) = a.try_as_row_major_slice_mut() {
        // Hot path for adjacent columns of a packed eigenvector or
        // singular-vector matrix, viewed through its transpose.
        let (top, bottom) = data.split_at_mut(hi * ncols);
        let x = &mut top[lo * ncols..(lo + 1) * ncols];
        let y = &mut bottom[..ncols];
        rotate(x, y, i > j, c, s);
        return Ok(());
    }
    rotate_strided(a, i, j, c, s)
}

fn rotate_strided(mut a: MatMut<'_, f64>, i: usize, j: usize, c: f64, s: f64) -> Result<()> {
    let (lo, hi) = (i.min(j), i.max(j));
    let ncols = a.ncols();
    if a.is_row_major() {
        let (mut top, mut bottom) = a.reborrow_mut().split_at_row_mut(hi)?;
        if let (Some(x), Some(y)) = (
            top.row_slice_mut(lo, 0, ncols),
            bottom.row_slice_mut(0, 0, ncols),
        ) {
            rotate(x, y, i > j, c, s);
            return Ok(());
        }
    }

    with_fma(
        #[inline(always)]
        move || {
            for k in 0..ncols {
                (a[(i, k)], a[(j, k)]) = apply_givens_pair(c, s, a[(i, k)], a[(j, k)]);
            }
        },
    );
    Ok(())
}

/// Apply the coefficients from [`givens_rotation`] to a pair of scalars.
///
/// Returns `(c*x + s*y, c*y - s*x)`, rounding each sine product before
/// fusing the cosine product with the addition. Both expressions are
/// evaluated even for an identity rotation, so a zero may change sign.
/// Incremental QR and adjacent symmetric QR rotations use this same order.
#[inline(always)]
#[must_use]
pub fn apply_givens_pair(c: f64, s: f64, x: f64, y: f64) -> (f64, f64) {
    (c.mul_add(x, s * y), c.mul_add(y, -s * x))
}

// Keep the two multiply-adds in scalar order, including when the
// requested row order is reversed. Dispatch once for the whole pair.
#[inline(always)]
fn rotate(lo: &mut [f64], hi: &mut [f64], reversed: bool, c: f64, s: f64) {
    let (row_i, row_j) = if reversed { (hi, lo) } else { (lo, hi) };
    with_fma(
        #[inline(always)]
        move || {
            for (ai, aj) in row_i.iter_mut().zip(row_j) {
                (*ai, *aj) = apply_givens_pair(c, s, *ai, *aj);
            }
        },
    );
}

/// Apply Givens rotation $G^\top = \begin{bmatrix} c & -s \\ s & c \end{bmatrix}$ from the
/// right to distinct columns `(i, j)` of `a` in place:
///
/// $$\begin{aligned}
/// a_{k, i}' &= c \, a_{k, i} + s \, a_{k, j}, \\
/// a_{k, j}' &= c \, a_{k, j} - s \, a_{k, i}
/// \end{aligned}$$
///
/// for every row $k \in [0, \text{nrows})$. Pairs directly with [`apply_givens_rows`] so
/// similarity transforms $G A G^\top$ use the exact same `(c, s)` from [`givens_rotation`].
/// Uses a contiguous slice fast path for column-major views (via zero-copy transpose) and
/// performs strictly zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `i >= a.ncols()`, `j >= a.ncols()`, or `i == j`.
#[inline(always)]
pub fn apply_givens_cols(a: MatMut<'_, f64>, i: usize, j: usize, c: f64, s: f64) -> Result<()> {
    let ncols = a.ncols();
    if i >= ncols || j >= ncols {
        return Err(Error::InvalidInput {
            detail: format!("apply_givens_cols indices ({i}, {j}) out of bounds for ncols={ncols}"),
        });
    }
    if i == j {
        return Err(Error::InvalidInput {
            detail: format!("apply_givens_cols requires distinct col indices, got i == j == {i}"),
        });
    }
    apply_givens_rows(a.transpose_mut(), i, j, c, s)
}

#[cfg(test)]
mod tests {
    use linearspan_core::{Error, Mat};

    use super::{apply_givens_cols, apply_givens_pair, apply_givens_rows, givens_rotation};

    #[test]
    fn scalar_rotation_fuses_only_the_cosine_product() {
        // The cancellation residual relies on an exact power of two.
        let d = super::pow2_f64(-27);
        let (x, y) = apply_givens_pair(1.0 - d, 1.0, 1.0 + d, -1.0);
        assert_eq!((x, y), (-d * d, -2.0));
        let (x, y) = apply_givens_pair(1.0, 0.0, -0.0, 0.0);
        assert_eq!((x.to_bits(), y.to_bits()), (0, 0));
    }

    #[test]
    fn reversed_rotations_preserve_fma_order_and_padding() {
        use linearspan_core::MatMut;
        let (c, s, _) = givens_rotation(-3.0, 4.0);
        let samples = [
            0.0,
            -0.0,
            1.0,
            -0.1,
            f64::from_bits(1),
            -1e-307,
            1e300,
            -2.0,
        ];
        for n in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33] {
            for (rs, cs) in [(n.max(1), 1), (n + 3, 1), (2 * n + 1, 2)] {
                for (i, j) in [(1, 2), (3, 0)] {
                    let mut expected = vec![73.0; 4 * rs + 2];
                    for k in 0..n {
                        expected[1 + i * rs + k * cs] = samples[k % 8];
                        expected[1 + j * rs + k * cs] = samples[(3 * k + 1) % 8];
                    }
                    let mut rows = expected.clone();
                    let mut cols = expected.clone();
                    for k in 0..n {
                        let (a, b) = (1 + i * rs + k * cs, 1 + j * rs + k * cs);
                        let (x, y) = (expected[a], expected[b]);
                        expected[a] = c.mul_add(x, s * y);
                        expected[b] = c.mul_add(y, -s * x);
                    }
                    let a = MatMut::from_strided_slice_mut(&mut rows[1..], 4, n, rs, cs).unwrap();
                    apply_givens_rows(a, i, j, c, s).unwrap();
                    let a = MatMut::from_strided_slice_mut(&mut cols[1..], n, 4, cs, rs).unwrap();
                    apply_givens_cols(a, i, j, c, s).unwrap();
                    for actual in [&rows, &cols] {
                        for (x, y) in actual.iter().zip(&expected) {
                            assert_eq!(x.to_bits(), y.to_bits(), "n={n}, strides ({rs},{cs})");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn givens_rotation_covers_zeros_signs_extreme_scales_and_mismatched_exponents() {
        assert_eq!(givens_rotation(0.0, 0.0), (1.0, 0.0, 0.0));
        assert_eq!(givens_rotation(-3.5, 0.0), (1.0, 0.0, -3.5));
        assert_eq!(givens_rotation(0.0, 4.0), (0.0, 1.0, 4.0));
        assert_eq!(givens_rotation(0.0, -4.0), (0.0, -1.0, 4.0));

        // Standard and negative `a` (continuity with b -> 0 keeps c >= 0).
        for &(a, b) in &[(3.0, 4.0), (-3.0, 4.0), (3.0, -4.0), (-3.0, -4.0)] {
            let (c, s, r) = givens_rotation(a, b);
            assert!(c >= 0.0);
            assert!((c * c + s * s - 1.0).abs() <= 4.0 * f64::EPSILON);
            assert!((c * a + s * b - r).abs() <= 4.0 * f64::EPSILON * r.abs());
            assert!((-s * a + c * b).abs() <= 4.0 * f64::EPSILON * r.abs());
        }

        // Extreme uniform scales: 1e-308, subnormals, 1e307, 1e308.
        for scale in [1e-308_f64, 1e-200, 1e200, 1e307] {
            let (a, b) = (3.0 * scale, -4.0 * scale);
            let (c, s, r) = givens_rotation(a, b);
            assert!(c.is_finite() && s.is_finite() && r.is_finite());
            assert!((c - 0.6).abs() <= 4.0 * f64::EPSILON);
            assert!((s + 0.8).abs() <= 4.0 * f64::EPSILON);
            assert!((r / (5.0 * scale) - 1.0).abs() <= 4.0 * f64::EPSILON);
        }

        // Deep subnormals: (3 * min_sub, 4 * min_sub) -> exact (0.6, 0.8, 5 * min_sub).
        let (c_sub, s_sub, r_sub) = givens_rotation(f64::from_bits(3), f64::from_bits(4));
        assert!((c_sub - 0.6).abs() <= 4.0 * f64::EPSILON);
        assert!((s_sub - 0.8).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(r_sub, f64::from_bits(5));

        // Mismatched scales (1e150, 1e-150): s = 1e-300 must NOT flush to zero!
        let (c_mm, s_mm, r_mm) = givens_rotation(1e150, 1e-150);
        assert_eq!(c_mm, 1.0);
        assert!((s_mm / 1e-300 - 1.0).abs() <= 1e-14);
        assert!((r_mm / 1e150 - 1.0).abs() <= 1e-14);

        // Exact f64::MAX hypotenuse boundary pair.
        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        let (c_max, s_max, r_max) = givens_rotation(bx, by);
        assert!(c_max.is_finite() && s_max.is_finite());
        assert_eq!(r_max, f64::MAX);
    }

    #[test]
    fn apply_givens_rows_and_cols_annihilate_and_preserve_symmetry_across_layouts() {
        let orig = Mat::from_fn(5, 5, |i, j| {
            let lo = i.min(j) as f64;
            let hi = i.max(j) as f64;
            (lo + 1.0) * 0.7 - hi * 0.3 + if i == j { 2.0 } else { 0.0 }
        });

        // Test both ColMajor and RowMajor, and both i < j and i > j ordering.
        for &(i, j) in &[(1_usize, 3_usize), (4_usize, 1_usize)] {
            let (c, s, r) = givens_rotation(orig[(i, 0)], orig[(j, 0)]);
            let mut cm = orig.clone();
            let mut rm = orig.to_row_major();
            apply_givens_rows(cm.as_mut(), i, j, c, s).unwrap();
            apply_givens_rows(rm.as_mut(), i, j, c, s).unwrap();

            assert!((cm[(i, 0)] - r).abs() <= 1e-13);
            assert!(cm[(j, 0)].abs() <= 1e-13);
            for row in 0..5 {
                for col in 0..5 {
                    assert!((cm[(row, col)] - rm[(row, col)]).abs() <= 1e-14);
                }
            }

            // Similarity transform G A G^T preserves symmetry and trace!
            apply_givens_cols(cm.as_mut(), i, j, c, s).unwrap();
            apply_givens_cols(rm.as_mut(), i, j, c, s).unwrap();
            for row in 0..5 {
                for col in 0..5 {
                    assert!((cm[(row, col)] - cm[(col, row)]).abs() <= 1e-13);
                    assert!((cm[(row, col)] - rm[(row, col)]).abs() <= 1e-14);
                }
            }
            let tr_before: f64 = (0..5).map(|k| orig[(k, k)]).sum();
            let tr_after: f64 = (0..5).map(|k| cm[(k, k)]).sum();
            assert!((tr_before - tr_after).abs() <= 1e-13);
        }

        // Error checks: out of bounds and i == j.
        let mut m = orig.clone();
        assert!(matches!(
            apply_givens_rows(m.as_mut(), 2, 2, 1.0, 0.0),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            apply_givens_rows(m.as_mut(), 0, 5, 1.0, 0.0),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            apply_givens_cols(m.as_mut(), 3, 3, 1.0, 0.0),
            Err(Error::InvalidInput { .. })
        ));
        assert!(matches!(
            apply_givens_cols(m.as_mut(), 5, 0, 1.0, 0.0),
            Err(Error::InvalidInput { .. })
        ));
    }
}
