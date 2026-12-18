//! Shared regression fixtures for the two direct sparse SPD paths.
#![allow(
    clippy::unwrap_used,
    reason = "fixed lower triangles and expected SPD fixtures"
)]

use linearspan_blas as _;
use linearspan_core::{Error, Result};
use linearspan_sparse::{BandedCholesky, CscMat, SparseCholesky};

fn factors(bands: &[&[f64]]) -> (Result<BandedCholesky>, Result<SparseCholesky>) {
    let n = bands[0].len();
    let mut lower = Vec::new();
    for (k, band) in bands.iter().enumerate() {
        for (j, &x) in band.iter().enumerate() {
            if x != 0.0 {
                lower.push((j + k, j, x));
            }
        }
    }
    let a = CscMat::from_triplets(n, n, &lower).unwrap();
    (BandedCholesky::factor(bands), SparseCholesky::factor(&a))
}

fn reject(bands: &[&[f64]]) {
    let (b, s) = factors(bands);
    assert!(matches!(b, Err(Error::NotPositiveDefinite { .. })), "{b:?}");
    assert!(matches!(s, Err(Error::NotPositiveDefinite { .. })), "{s:?}");
}

#[test]
fn one_ulp_separates_indefinite_singular_and_positive() {
    // The null vector of 33 I - 11 J is (1,1,1). Perturbing its
    // final diagonal by h gives determinant 363 h and final pivot h.
    for gap in [1, 40] {
        for e in [0, 400] {
            let n = 2 * gap + 1;
            let mut bands: Vec<_> = (0..n).map(|i| vec![0.; n - i]).collect();
            bands[0].fill(1.);
            let high = 2f64.powi(e);
            let low = 2f64.powi(-e);
            bands[0][0] = 22. * high * high;
            bands[0][gap] = 22.;
            bands[gap][0] = -11. * high;
            bands[gap][gap] = -11. * low;
            bands[2 * gap][0] = -11.;
            for d in [22f64.next_down(), 22., 22f64.next_up()] {
                bands[0][2 * gap] = d * low * low;
                let refs: Vec<_> = bands.iter().map(Vec::as_slice).collect();
                if d <= 22. {
                    reject(&refs);
                } else {
                    let (b, s) = factors(&refs);
                    let b = b.unwrap();
                    let expected = (363. * (d - 22.)).ln();
                    assert!(
                        (b.factor_entry(n - 1, n - 1) / ((d - 22.).sqrt() * low) - 1.).abs()
                            < 1e-14
                    );
                    assert!((b.log_det() - expected).abs() < 1e-12);
                    assert!((s.unwrap().log_det() - expected).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn rank_one_block_and_long_singular_gram_chain() {
    reject(&[&[2.; 3], &[2.; 2], &[2.]]);
    // A = 2 B^T B with rows e_i - 2 e_(i+1). The null vector
    // (2^31, ..., 2, 1) amplifies errors long before the last step.
    let mut diagonal = [10.; 32];
    diagonal[0] = 2.;
    diagonal[31] = 8.;
    reject(&[&diagonal, &[-4.; 31]]);
}

#[test]
fn tiny_positive_minor_has_exactly_zero_mixed_edge() {
    let eps = f64::EPSILON;
    let x = 1. + eps;
    let y = 1. + 2f64.powi(-25) + 2. * eps;
    let z = 1. + 2f64.powi(-26) + eps;
    // xy-z² = eps². Row 2 matches row 0 up to its diagonal,
    // so division of the rounded residual by L11 is unreliable.
    let (b, s) = factors(&[&[x, y, 2.], &[z, z], &[x]]);
    let b = b.unwrap();
    assert_eq!(b.factor_entry(2, 1), 0.);
    assert!((b.factor_entry(2, 2) - (2. - x).sqrt()).abs() < 1e-15);
    let expected = 2. * eps.ln() + (2. - x).ln();
    assert!((b.log_det() - expected).abs() < 1e-13);
    let s = s.unwrap();
    assert!((s.log_det() - expected).abs() < 1e-13);
    // Undo the symbolic permutation so the fragile pivot comes
    // second in CSC too. The dense pattern stays unchanged.
    let p = s.perm();
    let mut lower = Vec::new();
    for (i, row) in [[x, z, x], [z, y, z], [x, z, 2.]].iter().enumerate() {
        for j in 0..=i {
            lower.push((p[i].max(p[j]), p[i].min(p[j]), row[j]));
        }
    }
    let a = CscMat::from_triplets(3, 3, &lower).unwrap();
    let aligned = SparseCholesky::factor(&a).unwrap();
    assert_eq!(aligned.perm(), p);
    let mut rhs = [0.; 3];
    rhs[p[2]] = 2. - x;
    let solution = aligned.solve(&rhs).unwrap();
    assert!((solution[p[0]] + 1.).abs() < 1e-14);
    assert_eq!(solution[p[1]], 0.);
    assert!((solution[p[2]] - 1.).abs() < 1e-14);
}
