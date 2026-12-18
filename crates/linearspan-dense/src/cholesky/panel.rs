//! Tall Cholesky panels and the strict diagonal dominance certificate.
use super::{CHOL_NB, cholesky_unblocked_in_place};
use linearspan_blas::trsm_lower_t_right_in_place;
use linearspan_core::{Error, MatMut, MatRef, Par, Result, Workspace};

/// Factor the small diagonal block on the stack. Its column spans would
/// otherwise overlap the RHS buffer in a column-major panel. The separate
/// block also lets us restart in strict column order on a disputed pivot.
pub(super) fn factor_panel(mut panel: MatMut<'_, f64>, offset: usize) -> Result<()> {
    let width = panel.ncols();
    let rem = panel.nrows() - width;
    if rem < 32 {
        return cholesky_unblocked_in_place(panel, offset);
    }
    let col_error = || Error::InvalidInput {
        detail: "expected contiguous Cholesky panel columns".to_owned(),
    };
    let mut tile = [0.; CHOL_NB * CHOL_NB];
    let mut top = MatMut::from_col_major_slice_mut(&mut tile[..width * width], width, width)?;
    for j in 0..width {
        let src = panel.col_slice_mut(j, j, width - j).ok_or_else(col_error)?;
        top.col_slice_mut(j, j, width - j)
            .ok_or_else(col_error)?
            .copy_from_slice(src);
    }
    if cholesky_unblocked_in_place(top.reborrow_mut(), offset).is_err() {
        // Earlier divisions below the diagonal block can fail first.
        // The condition probe also needs a complete prefix of columns.
        return cholesky_unblocked_in_place(panel, offset);
    }
    // The column-wise GEMV skips zero coefficients, which can affect the
    // sign of an exactly zero RHS. Keep its rule on such panels.
    if tile[..width * width]
        .chunks_exact(width)
        .enumerate()
        .any(|(j, c)| c[j + 1..].iter().fold(false, |hit, x| hit | (*x == 0.0)))
    {
        return cholesky_unblocked_in_place(panel, offset);
    }
    let top = MatRef::from_col_major_slice(&tile[..width * width], width, width)?;
    for (j, col) in tile[..width * width].chunks_exact(width).enumerate() {
        panel
            .col_slice_mut(j, j, width - j)
            .ok_or_else(col_error)?
            .copy_from_slice(&col[j..]);
    }
    // TRSM needs no scratch up to order 64. The following SYRK validates
    // every solved entry before using it or writing the trailing matrix.
    trsm_lower_t_right_in_place(
        top,
        panel.subrows_mut(width, rem)?,
        Par::Seq,
        &mut Workspace::new(),
    )
}

/// Recover the same first overflowing division as the column-wise path.
/// The lower update validates its factors in column order before C.
pub(super) fn update_error(err: Error, offset: usize, rows: usize) -> Error {
    match err {
        Error::NonFiniteInput { ref name, index } if name == "a" => {
            super::column_overflow(offset + index / rows)
        }
        other => other,
    }
}

/// Certify strict diagonal dominance of the symmetric matrix represented
/// by its lower triangle. Only for validated, ordinary-scale inputs.
/// For n <= 2^20 a positive summand sees fewer than n+16 additions,
/// so gamma_(n+16) < 2^-32. Requiring a 2^-8 gap leaves room for that
/// bound and for rounding the comparison threshold. Thus every exact
/// Gershgorin interval lies strictly above zero.
pub(super) fn dominant(a: MatRef<'_, f64>, radii: &mut [f64]) -> bool {
    let Some((data, ld)) = a.try_strided_col_major() else {
        return false;
    };
    let n = a.nrows();
    if n > 1 << 20 {
        return false;
    }
    radii.fill(0.);
    let minimum = crate::pow2_f64(-256);
    for j in 0..n {
        let off = j * ld;
        let d = data[off + j];
        if !(crate::pow2_f64(-128)..=crate::pow2_f64(128)).contains(&d) {
            return false;
        }
        // Each value counts toward two radii. The suffix of this column
        // completes radius j and feeds the as yet incomplete later rows.
        let (blocks, tail) = data[off + j + 1..off + n].as_chunks::<8>();
        let (tracked, rest) = radii[j + 1..].as_chunks_mut::<8>();
        let mut acc = [0.; 8];
        let mut ordinary = true;
        for (x, r) in blocks.iter().zip(tracked) {
            for t in 0..8 {
                let v = x[t].abs();
                ordinary &= (v == 0.0) | (v >= minimum);
                r[t] += v;
                acc[t] += v;
            }
        }
        let mut sum = acc.into_iter().sum::<f64>();
        for (x, r) in tail.iter().zip(rest) {
            let v = x.abs();
            ordinary &= (v == 0.0) | (v >= minimum);
            *r += v;
            sum += v;
        }
        if !ordinary || radii[j] + sum >= d * (255.0 / 256.0) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{CHOL_NB, cholesky_unblocked_in_place, dominant, factor_panel};
    use crate::Cholesky;
    use linearspan_core::{Error, Mat, Par, Workspace};

    #[test]
    fn dominance_needs_both_halves_a_margin_and_ordinary_scales() {
        let n = 97;
        let mut a = Mat::from_fn(
            n,
            n,
            |i, j| if i < j { f64::NAN } else { f64::from(i == j) },
        );
        let mut r = vec![0.; n];
        a[(n - 1, 0)] = 0.5;
        a[(n - 1, 1)] = 0.25;
        assert!(dominant(a.as_ref(), &mut r));
        // Only the last row combines both entries. A check of just the
        // stored columns would miss the borderline and singular cases.
        for x in [(255.0_f64 / 256.0 - 0.5), 0.5, 0.5_f64.next_up()] {
            a[(n - 1, 1)] = x;
            assert!(!dominant(a.as_ref(), &mut r));
        }
        a[(n - 1, 1)] = f64::from_bits(1);
        assert!(!dominant(a.as_ref(), &mut r));
        a[(n - 1, 1)] = 0.125;
        for d in [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1)] {
            a[(5, 5)] = d;
            assert!(!dominant(a.as_ref(), &mut r));
        }
    }

    fn panel_entry(i: usize, j: usize) -> f64 {
        if i < j {
            f64::NAN
        } else if i == j {
            4.
        } else {
            ((i * 7 + j * 19) % 53 + 1) as f64 / 4096.
        }
    }

    #[test]
    fn packed_panels_match_column_order_including_fringe_and_zero_coefficients() {
        use crate::cholesky::{factor_panel_column, tile};
        for n in [
            4,
            7,
            8,
            9,
            10,
            11,
            31,
            32,
            CHOL_NB,
            CHOL_NB + 1,
            CHOL_NB + 13,
        ] {
            let width = n.min(CHOL_NB);
            let mut a = Mat::from_fn(n, width, panel_entry);
            for zeros in [false, true] {
                if zeros {
                    let j = width - 3;
                    for k in 0..j {
                        a[(j, k)] = 0.;
                    }
                    a[(n - 1, 0)] = -1.;
                    a[(n - 1, j)] = -0.;
                }
                let src = a.try_as_col_major_slice().unwrap();
                let mut expected = src.to_vec();
                for j in 0..width {
                    let (left, right) = expected.split_at_mut(j * n);
                    factor_panel_column(left, n, &mut right[..n], j, 7 + j).unwrap();
                }
                let mut actual = src.to_vec();
                tile::factor(None, &mut actual, n, width, 7).unwrap();
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n={n} zeros={zeros}"
                );
                if n == width {
                    let owned = Cholesky::factor(a.as_ref()).unwrap();
                    for j in 0..n {
                        for i in 0..n {
                            let want = if i < j { 0. } else { expected[j * n + i] };
                            assert_eq!(
                                owned.lower_factor()[(i, j)].to_bits(),
                                want.to_bits(),
                                "n={n} zeros={zeros} ({i},{j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn private_input_errors_precede_overflow_and_failed_pivots() {
        let n = 8;
        let mut a = Mat::from_fn(n, n, panel_entry);
        a[(0, 0)] = 0.25;
        a[(n - 1, 0)] = f64::MAX;
        a[(5, 5)] = -1.;
        // The first tile succeeds on top but overflows below it.
        assert_eq!(
            Cholesky::factor(a.as_ref()).unwrap_err(),
            super::super::column_overflow(0)
        );
        assert_eq!(
            Cholesky::factor_in_place(a.clone().as_mut(), Par::Seq, &mut Workspace::new())
                .unwrap_err(),
            super::super::column_overflow(0)
        );
        for (i, j) in [(3, 1), (7, 1), (6, 5), (7, 7)] {
            let mut bad = a.clone();
            bad[(i, j)] = f64::NAN;
            assert_eq!(
                Cholesky::factor(bad.as_ref()).unwrap_err(),
                Error::NonFiniteInput {
                    name: "a".into(),
                    index: j * n + i
                }
            );
        }
    }

    #[test]
    fn tall_panel_matches_column_recurrence_down_to_signed_zeros() {
        for rem in [31, 32, 33, 39, 40, 57] {
            let height = CHOL_NB + rem;
            for zeros in [false, true] {
                let mut expected = Mat::from_fn(height, CHOL_NB, panel_entry);
                if zeros {
                    expected[(1, 0)] = -0.;
                    expected[(height - 1, 0)] = -1.;
                    expected[(height - 1, 1)] = -0.;
                }
                expected[(height - 2, 0)] = f64::from_bits(3);
                let mut actual = expected.clone();
                cholesky_unblocked_in_place(expected.as_mut(), 7).unwrap();
                factor_panel(actual.as_mut(), 7).unwrap();
                for j in 0..CHOL_NB {
                    for i in 0..height {
                        assert_eq!(
                            actual[(i, j)].to_bits(),
                            expected[(i, j)].to_bits(),
                            "rem={rem} i={i} j={j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn first_overflow_below_the_diagonal_block_precedes_a_later_bad_pivot() {
        let n = CHOL_NB + 39;
        for d in [4., -1.] {
            let mut a = Mat::from_fn(n, n, panel_entry);
            a[(0, 0)] = 0.25;
            a[(n - 1, 0)] = f64::MAX;
            a[(3, 3)] = d;
            let err = Error::NumericalInstability {
                detail: "cholesky column 0 overflowed during pivot division".to_owned(),
            };
            assert_eq!(Cholesky::factor(a.as_ref()).unwrap_err(), err);
            assert_eq!(
                Cholesky::factor_in_place(a.as_mut(), Par::Threads(4), &mut Workspace::new())
                    .unwrap_err(),
                err
            );
        }
    }

    #[test]
    fn row_major_validation_and_mirroring_preserve_order_and_padding() {
        use linearspan_core::MatMut;
        let marker = f64::from_bits(f64::NAN.to_bits() + 57);
        for n in [1, 7, 8, 9, 15, 16, 17, 81, 95, 96, 97, 193, 257] {
            let a = Mat::from_fn(n, n, panel_entry);
            let expected = Cholesky::factor_with_par(a.as_ref(), Par::Seq).unwrap();
            let ld = n + 3;
            let mut data = vec![marker; n * ld];
            for i in 0..n {
                for j in 0..=i {
                    data[i * ld + j] = a[(i, j)];
                }
            }
            let mut ws = Workspace::new();
            if n > 2 {
                data[(n - 1) * ld] = f64::INFINITY;
                data[ld + 1] = f64::NEG_INFINITY;
                let before = data.clone();
                let row = MatMut::from_strided_slice_mut(&mut data, n, n, ld, 1).unwrap();
                let err = Cholesky::factor_in_place(row, Par::Seq, &mut ws).unwrap_err();
                assert_eq!(
                    err,
                    Error::NonFiniteInput {
                        name: "a".to_owned(),
                        index: n - 1
                    }
                );
                assert!(
                    data.iter()
                        .zip(before)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
                data[(n - 1) * ld] = a[(n - 1, 0)];
                data[ld + 1] = a[(1, 1)];
            }
            let row = MatMut::from_strided_slice_mut(&mut data, n, n, ld, 1).unwrap();
            Cholesky::factor_in_place(row, Par::Threads(4), &mut ws).unwrap();
            for (i, r) in data.chunks_exact(ld).enumerate() {
                for (j, x) in r[..n].iter().enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        expected.lower_factor()[(i, j)].to_bits(),
                        "n={n} at ({i},{j})"
                    );
                }
                assert!(r[n..].iter().all(|v| v.to_bits() == marker.to_bits()));
            }
        }
    }
}
