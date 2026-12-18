//! Public-path regressions for applying Householder reflectors after a D&C solve.

use linearspan_blas::gemm;
use linearspan_core::{Mat, MatRef, Par, Result, frobenius_norm};
use linearspan_dense::{SymEig, ThinSvd};

fn same_bits(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
    assert_eq!(a.shape(), b.shape());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            assert_eq!(a[(i, j)].to_bits(), b[(i, j)].to_bits(), "({i}, {j})");
        }
    }
}

fn orthogonality_defect(q: MatRef<'_, f64>) -> Result<f64> {
    let g = gemm(q.transpose(), q, Par::Seq)?;
    let err = Mat::from_fn(q.ncols(), q.ncols(), |i, j| g[(i, j)] - f64::from(i == j));
    frobenius_norm(err.as_ref())
}

fn reconstruction_error(
    a: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    d: &[f64],
    v: MatRef<'_, f64>,
) -> Result<f64> {
    let ud = Mat::from_fn(u.nrows(), u.ncols(), |i, j| u[(i, j)] * d[j]);
    let reconstructed = gemm(ud.as_ref(), v.transpose(), Par::Seq)?;
    let err = Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        a[(i, j)] - reconstructed[(i, j)]
    });
    Ok(frobenius_norm(err.as_ref())? / frobenius_norm(a)?)
}

#[test]
fn wide_spectrum_with_repeated_and_zero_modes() {
    // Pair the diagonal entries in a non-monotone order. Every power of
    // two is representable, even when the largest/smallest ratio overflows.
    let scales: Vec<_> = (0..65)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                2.0_f64.powi(30 * i - 990)
            }
        })
        .collect();
    let a = Mat::from_fn(
        130,
        130,
        |i, j| if i == j { scales[(i * 17) % 65] } else { 0.0 },
    );
    let eig = SymEig::factor(a.as_ref()).unwrap();
    let svd = ThinSvd::factor_thin(a.as_ref()).unwrap();
    for i in 0..130 {
        assert_eq!(eig.eigenvalues()[i], scales[i / 2]);
        assert_eq!(svd.singular_values()[129 - i], scales[i / 2]);
    }
    assert!(orthogonality_defect(eig.eigenvectors()).unwrap() < 1e-12);
    assert!(orthogonality_defect(svd.u()).unwrap() < 1e-12);
    assert!(orthogonality_defect(svd.v()).unwrap() < 1e-12);
}

#[test]
fn interleaved_poles_restore_the_original_basis_across_thread_counts() {
    // A uniform chain has a closed-form spectrum. Its two odd/even-sized
    // children interleave at the merge, so sorting the roots alone is insufficient.
    // A dense Householder similarity preserves that spectrum and makes
    // the back-transformation nontrivial. 257 leaves a partial WY block
    // and uneven column slabs just above the parallel dispatch threshold.
    let n = 257;
    let row_sum = |i: usize| if i == 0 || i == n - 1 { 4.0 } else { 5.0 };
    let h = 2.0 / n as f64;
    let chain = Mat::from_fn(n, n, |i, j| {
        let entry = match i.abs_diff(j) {
            0 => 3.0,
            1 => 1.0,
            _ => 0.0,
        };
        entry - h * (row_sum(i) + row_sum(j)) + h * h * (5 * n - 2) as f64
    });
    let eig = SymEig::factor_with_par(chain.as_ref(), Par::Seq).unwrap();
    let other = SymEig::factor_with_par(chain.as_ref(), Par::Threads(4)).unwrap();
    for (i, &x) in eig.eigenvalues().iter().enumerate() {
        let angle = std::f64::consts::PI * (i + 1) as f64 / (n + 1) as f64;
        assert!((x - (3.0 - 2.0 * angle.cos())).abs() < 1e-12);
        assert_eq!(x.to_bits(), other.eigenvalues()[i].to_bits());
    }
    let q = eig.eigenvectors();
    same_bits(q, other.eigenvectors());
    assert!(orthogonality_defect(q).unwrap() < 1e-12);
    assert!(reconstruction_error(chain.as_ref(), q, eig.eigenvalues(), q).unwrap() < 1e-12);

    // The extra rows must participate in the left reflectors. Transposition
    // places the same requirement on the right basis of a wide matrix.
    let tall = Mat::from_fn(n + 21, n, |i, j| {
        ((i * 239 + j * 31 + i * j * 13 + 7) as f64).sin()
    });
    for a in [tall.as_ref(), tall.as_ref().transpose()] {
        let svd = ThinSvd::factor_thin_with_par(a, Par::Seq).unwrap();
        let other = ThinSvd::factor_thin_with_par(a, Par::Threads(4)).unwrap();
        for (&x, &y) in svd.singular_values().iter().zip(other.singular_values()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        same_bits(svd.u(), other.u());
        same_bits(svd.v(), other.v());
        assert!(orthogonality_defect(svd.u()).unwrap() < 1e-12);
        assert!(orthogonality_defect(svd.v()).unwrap() < 1e-12);
        assert!(reconstruction_error(a, svd.u(), svd.singular_values(), svd.v()).unwrap() < 1e-12);
    }
}
