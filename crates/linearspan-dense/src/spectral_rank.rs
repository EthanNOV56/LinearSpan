//! Distinguish unrepresentable spectral values from true null directions.
//!
//! This check runs only after a computed nonzero would round to zero on
//! restoring the original units. Singular values and eigenvalues share it.
//! No numerical rank threshold is applied to the original binary64 matrix.

use linearspan_core::{Error, MatRef, Result, Workspace};

/// Every finite binary64 number x is an integer times 2^-1074. Compute that
/// integer modulo a 31-bit prime without ever scaling x in floating point.
fn residue(x: f64, p: u64) -> u64 {
    let bits = x.to_bits();
    let e = (bits >> 52) & 2047;
    let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(e != 0) << 52);
    let mut value = mantissa % p;
    let mut shift = e.saturating_sub(1);
    let mut factor = 2;
    while shift != 0 {
        if shift & 1 != 0 {
            value = value * factor % p;
        }
        shift >>= 1;
        factor = factor * factor % p;
    }
    if bits >> 63 != 0 && value != 0 {
        p - value
    } else {
        value
    }
}

/// Rank over the prime field is a lower bound for rank over the reals.
/// Eliminate one row at a time. Store 31-bit residues exactly in already
/// allocated f64 buffers, and do all field arithmetic in u64.
fn rank_mod(
    a: MatRef<'_, f64>,
    symmetric: bool,
    p: u64,
    retained: usize,
    basis: &mut [f64],
    row: &mut [f64],
) -> bool {
    let n = a.ncols();
    basis.fill(0.0);
    let mut rank = 0;
    for i in 0..a.nrows() {
        for j in 0..n {
            let mut value = residue(a[(i, j)], p);
            if symmetric {
                value = (value + residue(a[(j, i)], p)) % p;
            }
            row[j] = value as f64;
        }
        for j in 0..n {
            let x = row[j] as u64;
            if x == 0 {
                continue;
            }
            let pivot = &mut basis[j * n..(j + 1) * n];
            let y = pivot[j] as u64;
            if y == 0 {
                rank += 1;
                if rank > retained {
                    return true;
                }
                pivot[j..].copy_from_slice(&row[j..]);
                break;
            }
            for t in (j + 1)..n {
                // 0 <= x,y,row[t],pivot[t] < p. Adding p^2 avoids
                // unsigned subtraction overflow, and 2*p^2 fits u64.
                row[t] = ((row[t] as u64 * y + p * p - x * pivot[t] as u64) % p) as f64;
            }
        }
    }
    false
}

/// A rounded spectral zero can be a structural zero perturbed by roundoff.
/// Reject only if there is a nonvanishing minor of order retained+1.
/// A product of distinct primes exceeding the Hadamard bound suffices
/// to prove that every such minor vanishes when no witness is found.
pub(crate) fn check_rank(
    original: MatRef<'_, f64>,
    symmetric: bool,
    retained: usize,
    basis: &mut [f64],
    row: &mut [f64],
) -> Result<()> {
    let a = if original.nrows() >= original.ncols() {
        original
    } else {
        original.transpose()
    };
    let size = retained + 1;
    let mut min_bit = i32::MAX;
    let mut max_bit = i32::MIN;
    let mut distinct = 0;
    for j in 0..a.ncols() {
        let mut first = None;
        for i in 0..a.nrows() {
            if first.is_none() && (a[(i, j)] != 0.0 || (symmetric && a[(j, i)] != 0.0)) {
                first = Some(i);
            }
            let value = a[(i, j)].abs();
            if value > 0.0 {
                let exponent = crate::ilog2_floor_pos(value);
                let trailing = (value.to_bits() & ((1u64 << 52) - 1))
                    .trailing_zeros()
                    .min(52) as i32;
                min_bit = min_bit.min((exponent - 52).max(-1074) + trailing);
                max_bit = max_bit.max(exponent);
            }
        }
        // Zero or repeated columns give an immediate upper bound on rank.
        if let Some(first) = first {
            let equal = |col: usize, i: usize| {
                a[(i, j)] == a[(i, col)] && (!symmetric || a[(j, i)] == a[(col, i)])
            };
            if !(0..j).any(|col| equal(col, first) && (0..a.nrows()).all(|i| equal(col, i))) {
                distinct += 1;
            }
        }
    }
    if distinct <= retained {
        return Ok(());
    }
    let entry_bits = (max_bit - min_bit + 1) as usize + usize::from(symmetric);
    let row_bits = entry_bits + (size.ilog2() as usize + 1).div_ceil(2);
    // Dividing all entries by a common power of two does not change
    // rank over any odd prime. The row bound is for that reduced matrix.
    let mut bits = row_bits.checked_mul(size).ok_or(Error::AllocationFailed {
        bytes: usize::MAX,
        align: 64,
    })?;
    let mut p = (1u64 << 31) - 1;
    loop {
        if rank_mod(a, symmetric, p, retained, basis, row) {
            return Err(Error::NumericalInstability {
                detail: "nonzero spectral value underflowed to zero".to_owned(),
            });
        }
        bits = bits.saturating_sub(p.ilog2() as usize);
        if bits == 0 {
            return Ok(());
        }
        loop {
            if p <= 3 {
                return Err(Error::NumericalInstability {
                    detail: "rank verification exhausted its prime field budget".to_owned(),
                });
            }
            p -= 2;
            let mut d = 3;
            while d * d <= p && !p.is_multiple_of(d) {
                d += 2;
            }
            if d * d > p {
                break;
            }
        }
    }
}

pub(crate) fn check_unscaled_spectrum(
    a: MatRef<'_, f64>,
    symmetric: bool,
    values: &[f64],
    ws: &mut Workspace,
) -> Result<()> {
    let retained = values.iter().filter(|&&x| x != 0.0).count();
    let k = values.len();
    if retained == k {
        return Ok(());
    }
    let count = k
        .checked_mul(k)
        .and_then(|x| x.checked_add(k))
        .ok_or(Error::AllocationFailed {
            bytes: usize::MAX,
            align: 64,
        })?;
    let (buf, _) = ws.try_alloc::<f64>(count)?;
    let (basis, row) = buf.split_at_mut(k * k);
    check_rank(a, symmetric, retained, basis, row)
}

#[cfg(test)]
mod scaled_zeros {
    use crate::{GenSymEig, SymEig, ThinSvd};
    use linearspan_core::{Error, Mat, Par, Workspace};
    #[test]
    fn rejects_lost_modes_even_with_true_zeros_and_modular_cancellation() {
        let unit = f64::from_bits(1);
        // The last positive determinant is 2^31 - 1. The first prime
        // alone cannot distinguish this input from a rank-one matrix.
        for v in [
            [2., 1., 1., 1.],
            [2., 1., 1., 0.],
            [6442450943., 65536., 65536., 1.],
        ] {
            let a = Mat::from_fn(2, 2, |i, j| v[2 * i + j] * unit);
            assert!(matches!(
                SymEig::factor_with_par(a.as_ref(), Par::Seq),
                Err(Error::NumericalInstability { .. })
            ));
            assert!(matches!(
                ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                Err(Error::NumericalInstability { .. })
            ));
            let identity = Mat::identity(2, 2);
            assert!(matches!(
                GenSymEig::factor(a.as_ref(), identity.as_ref()),
                Err(Error::NumericalInstability { .. })
            ));
            if v[3] == 0.0 {
                let mut copy = a.clone();
                assert!(matches!(
                    SymEig::nearest_psd_in_place(copy.as_mut(), 0., &mut Workspace::new()),
                    Err(Error::NumericalInstability { .. })
                ));
            }
        }
        for (m, n) in [(3, 3), (3, 2), (2, 3)] {
            let a = Mat::from_fn(m, n, |i, j| {
                if i < 2 && j < 2 {
                    [2., 1., 1., 1.][2 * i + j] * unit
                } else {
                    0.0
                }
            });
            assert!(matches!(
                ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq),
                Err(Error::NumericalInstability { .. })
            ));
            if m == n {
                assert!(matches!(
                    SymEig::factor_with_par(a.as_ref(), Par::Seq),
                    Err(Error::NumericalInstability { .. })
                ));
            }
        }
    }
    #[test]
    fn keeps_representable_subnormals_and_structural_nullspaces() {
        let unit = f64::from_bits(1);
        for last in [0.0, unit] {
            let a = Mat::from_fn(2, 2, |i, j| {
                if i != j {
                    0.0
                } else if i == 0 {
                    2.0 * unit
                } else {
                    last
                }
            });
            let eig = SymEig::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
            assert_eq!(eig.eigenvalues(), &[last, 2.0 * unit]);
            assert_eq!(svd.singular_values(), &[2.0 * unit, last]);
        }
        for n in [2, 3, 4] {
            for repeated in [false, true] {
                let mut a = Mat::from_fn(n, n, |i, j| {
                    if repeated {
                        unit
                    } else {
                        ((i + 1) * (j + 1)) as f64 * unit
                    }
                });
                let eig = SymEig::factor_with_par(a.as_ref(), Par::Seq).unwrap();
                let svd = ThinSvd::factor_thin_with_par(a.as_ref(), Par::Seq).unwrap();
                assert!(eig.eigenvalues()[..n - 1].iter().all(|&x| x == 0.0));
                assert!(svd.singular_values()[1..].iter().all(|&x| x == 0.0));
                SymEig::nearest_psd_in_place(a.as_mut(), 0., &mut Workspace::new()).unwrap();
            }
        }
    }
}
