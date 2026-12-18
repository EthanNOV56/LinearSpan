//! Power-of-two equilibration for square linear systems.

use crate::scaled::{Scaled, ScaledScratch, sum_products, with_scaled};
use crate::{centered_rhs_shift, ilog2_floor_pos, pow2_f64, scale_by_pow2_exp};
use linearspan_blas::{
    trsm_lower_left_in_place, trsm_lower_t_left_in_place, trsm_unit_lower_left_in_place,
    trsm_upper_left_in_place, trsv_lower_in_place, trsv_lower_t_in_place, trsv_unit_lower_in_place,
    trsv_upper_in_place,
};
use linearspan_core::{Error, Execution, Mat, MatMut, MatRef, Result, Workspace, auto_gemm_par};

/// Check the finite result of applying a power of two to a matrix entry.
/// A rounded subnormal can carry into the smallest normal, so include the boundary.
#[inline]
pub(crate) fn scaling_lost_bits(value: f64, scaled: f64, shift: i32) -> bool {
    shift < 0 && scaled.abs() <= f64::MIN_POSITIVE && scale_by_pow2_exp(scaled, -shift) != value
}

// Exponents of D*b, without forming the unshifted product.
fn range(values: impl Iterator<Item = (f64, i32)>) -> Option<(i32, i32)> {
    let (mut lo, mut hi) = (i32::MAX, i32::MIN);
    for (value, row) in values {
        if value != 0.0 {
            let e = ilog2_floor_pos(value) + row;
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

#[derive(Clone, Debug)]
pub(crate) enum SolveRange {
    // For an exactly diagonal system retain the original divisors in
    // place of wide scratch. Two rounded divisions by sqrt(d) can turn a
    // finite quotient into infinity or hide actual overflow.
    Diagonal(Vec<f64>),
    Factored {
        wide_coefficients: bool,
        scratch: Option<ScaledScratch>,
    },
}

impl SolveRange {
    pub(crate) fn diagonal(a: MatRef<'_, f64>) -> Result<Self> {
        let mut d = Vec::new();
        crate::reuse::reserve(&mut d, a.nrows())?;
        d.extend((0..a.nrows()).map(|i| a[(i, i)]));
        Ok(Self::Diagonal(d))
    }

    pub(crate) fn new(factor: MatRef<'_, f64>) -> Result<Self> {
        // Centered inputs have exponents in [-26,26]. Limit coefficients and
        // solved rows to exponents [-224,224) and [-448,448), respectively.
        // A product then has its low bit >= -776 and even a 64-bit slice
        // sum is < 2^736. Dividing by a pivot still fits in normal f64.
        // Check each triangular pass: a long chain can exceed these bounds
        // even if a single off-diagonal multiplication cannot.
        let wide_coefficients = factor
            .as_storage_slice()
            .iter()
            .any(|&x| x != 0. && !(pow2_f64(-224)..pow2_f64(224)).contains(&x.abs()));
        Ok(Self::Factored {
            wide_coefficients,
            scratch: ScaledScratch::for_rows(factor.nrows())?,
        })
    }
}

fn diagonal(d: &[f64], b: impl Fn(usize) -> f64, mut set: impl FnMut(usize, f64)) -> Result<()> {
    let mut active = false;
    let mut nonzero = false;
    for (i, &diag) in d.iter().enumerate() {
        let rhs = b(i);
        let value = checked(rhs / diag)?;
        set(i, value);
        active |= rhs != 0.;
        nonzero |= value != 0.;
    }
    check_nonzero(!active || nonzero)
}

// Beyond the significand width, a substitution can erase a small
// RHS entry before two larger terms cancel.
const SIGNIFICAND: i32 = f64::MANTISSA_DIGITS as i32;

fn outside(x: f64) -> bool {
    x != 0. && !(pow2_f64(-448)..pow2_f64(448)).contains(&x.abs())
}

/// The two factorizations differ in permutation, diagonal and upper triangle.
pub(crate) struct Solve<'a> {
    pub(crate) factor: MatRef<'a, f64>,
    pub(crate) rows: &'a [i32],
    pub(crate) cols: &'a [i32],
    // LU has P, unit L and packed U. Cholesky has L and its transpose.
    pub(crate) perm: Option<&'a [usize]>,
    pub(crate) limits: &'a SolveRange,
}

impl Solve<'_> {
    fn src(&self, i: usize) -> usize {
        self.perm.map_or(i, |p| p[i])
    }

    pub(crate) fn column(&self, b: impl Fn(usize) -> f64, dst: &mut [f64]) -> Result<()> {
        let (wide, scratch) = match self.limits {
            SolveRange::Diagonal(d) => return diagonal(d, b, |i, y| dst[i] = y),
            SolveRange::Factored {
                wide_coefficients,
                scratch,
            } => (*wide_coefficients, scratch.as_ref()),
        };
        let Some((lo, hi)) = range(self.rows.iter().enumerate().map(|(i, &e)| (b(i), e))) else {
            dst.fill(0.);
            return Ok(());
        };
        if hi - lo >= SIGNIFICAND || wide {
            return self.wide(b, dst, scratch);
        }

        let shift = centered_rhs_shift(lo, hi);
        for (i, x) in dst.iter_mut().enumerate() {
            let k = self.src(i);
            *x = scale_by_pow2_exp(b(k), self.rows[k] + shift);
        }
        if self.perm.is_some() {
            trsv_unit_lower_in_place(self.factor, dst)?;
        } else {
            trsv_lower_in_place(self.factor, dst)?;
        }
        if dst.iter().copied().any(outside) {
            return self.wide(b, dst, scratch);
        }
        if self.perm.is_some() {
            trsv_upper_in_place(self.factor, dst)?;
        } else {
            trsv_lower_t_in_place(self.factor, dst)?;
        }
        if dst.iter().copied().any(outside) {
            return self.wide(b, dst, scratch);
        }
        let mut nonzero = false;
        for (x, &e) in dst.iter_mut().zip(self.cols) {
            *x = checked(scale_by_pow2_exp(*x, e - shift))?;
            nonzero |= *x != 0.;
        }
        check_nonzero(nonzero)
    }

    pub(crate) fn matrix(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        par: Execution<'_>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let wide = match self.limits {
            SolveRange::Diagonal(d) => {
                for j in 0..b.ncols() {
                    diagonal(d, |i| b[(i, j)], |i, y| out[(i, j)] = y)?;
                }
                return Ok(());
            }
            SolveRange::Factored {
                wide_coefficients, ..
            } => *wide_coefficients,
        };
        let Some((lo, hi)) = range((0..b.ncols()).flat_map(|j| {
            self.rows
                .iter()
                .enumerate()
                .map(move |(i, &e)| (b[(i, j)], e))
        })) else {
            out.fill(0.);
            return Ok(());
        };
        if hi - lo >= SIGNIFICAND || wide {
            return self.by_column(b, out, ws);
        }
        let shift = centered_rhs_shift(lo, hi);
        for j in 0..b.ncols() {
            for i in 0..b.nrows() {
                let k = self.src(i);
                out[(i, j)] = scale_by_pow2_exp(b[(k, j)], self.rows[k] + shift);
            }
        }
        if !self.batch(out.reborrow_mut(), par, ws)? {
            return self.by_column(b, out, ws);
        }
        for j in 0..b.ncols() {
            let mut nonzero = false;
            for (i, &e) in self.cols.iter().enumerate() {
                out[(i, j)] = checked(scale_by_pow2_exp(out[(i, j)], e - shift))?;
                nonzero |= out[(i, j)] != 0.;
            }
            check_nonzero(nonzero || (0..b.nrows()).all(|i| b[(i, j)] == 0.))?;
        }
        Ok(())
    }

    // Check each substitution separately. Back substitution can hide
    // a tiny forward result that has already lost its low bits.
    fn batch(
        &self,
        mut out: MatMut<'_, f64>,
        par: Execution<'_>,
        ws: &mut Workspace,
    ) -> Result<bool> {
        fn within_range(x: MatRef<'_, f64>) -> bool {
            (0..x.ncols()).all(|j| (0..x.nrows()).all(|i| !outside(x[(i, j)])))
        }
        if self.perm.is_some() {
            trsm_unit_lower_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        } else {
            trsm_lower_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        }
        if !within_range(out.as_ref()) {
            return Ok(false);
        }
        if self.perm.is_some() {
            trsm_upper_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        } else {
            trsm_lower_t_left_in_place(self.factor, out.reborrow_mut(), par, ws)?;
        }
        Ok(within_range(out.as_ref()))
    }

    /// Solve against identity columns without allocating a second matrix.
    /// Column j has a single nonzero row, so its input shift cancels rows[j].
    pub(crate) fn inverse(&self) -> Result<Mat<f64>> {
        let n = self.rows.len();
        let mut inv = Mat::try_zeros(n, n)?;
        let wide = match self.limits {
            SolveRange::Diagonal(d) => {
                for (i, &diag) in d.iter().enumerate() {
                    inv[(i, i)] = checked(1. / diag)?;
                }
                return Ok(inv);
            }
            SolveRange::Factored {
                wide_coefficients, ..
            } => *wide_coefficients,
        };
        if !wide {
            for i in 0..n {
                inv[(i, self.src(i))] = 1.;
            }
        }
        let par = auto_gemm_par(n, n, n);
        let batch = !wide && self.batch(inv.as_mut(), par.into(), &mut Workspace::new())?;
        let flat = inv
            .try_as_col_major_slice_mut()
            .ok_or_else(|| Error::InvalidInput {
                detail: "expected a column-major inverse".into(),
            })?;
        for (j, col) in flat.chunks_exact_mut(n).enumerate() {
            if batch {
                let mut nonzero = false;
                for (v, &e) in col.iter_mut().zip(self.cols) {
                    *v = checked(scale_by_pow2_exp(*v, e + self.rows[j]))?;
                    nonzero |= *v != 0.;
                }
                check_nonzero(nonzero)?;
            } else {
                self.column(|i| f64::from(i == j), col)?;
            }
        }
        if self.perm.is_none() {
            for j in 0..n {
                if inv[(j, j)] <= 0. {
                    return Err(Error::NumericalInstability {
                        detail: format!("equilibrated inverse has nonpositive diagonal at {j}"),
                    });
                }
                for i in j + 1..n {
                    inv[(j, i)] = inv[(i, j)];
                }
            }
        }
        Ok(inv)
    }

    fn by_column(
        &self,
        b: MatRef<'_, f64>,
        mut out: MatMut<'_, f64>,
        ws: &mut Workspace,
    ) -> Result<()> {
        let n = b.nrows();
        if let Some(data) = out.try_as_col_major_slice_mut() {
            for (j, dst) in data.chunks_exact_mut(n).enumerate() {
                self.column(|i| b[(i, j)], dst)?;
            }
            return Ok(());
        }
        let frame = ws.try_scope(Workspace::bytes_for::<f64>(n)?)?;
        let (buf, _) = frame.try_alloc::<f64>(n)?;
        for j in 0..b.ncols() {
            self.column(|i| b[(i, j)], buf)?;
            for i in 0..n {
                out[(i, j)] = buf[i];
            }
        }
        Ok(())
    }

    // A reversible shift on input is insufficient: the smallest entry
    // can be divided below 2^-1074 or a forward update can exceed MAX.
    // Keep independent exponents until both substitutions are complete.
    fn wide(
        &self,
        b: impl Fn(usize) -> f64,
        dst: &mut [f64],
        scratch: Option<&ScaledScratch>,
    ) -> Result<()> {
        let n = dst.len();
        let l = self.factor;
        let lu = self.perm.is_some();
        let u = if lu { l } else { l.transpose() };
        with_scaled(n, scratch, |v| {
            for i in 0..n {
                let k = self.src(i);
                let rhs = Scaled::new(b(k), i64::from(self.rows[k]));
                let t = residual(rhs, l, i, 0..i, v);
                v[i] = if lu { t } else { t.div(l[(i, i)].into()) };
            }
            for i in (0..n).rev() {
                let t = residual(v[i], u, i, i + 1..n, v);
                v[i] = t.div(u[(i, i)].into());
            }
            let mut nonzero = false;
            for ((x, &y), &e) in dst.iter_mut().zip(v.iter()).zip(self.cols) {
                *x = checked(y.restore(e))?;
                nonzero |= *x != 0.;
            }
            check_nonzero(nonzero)
        })
    }
}

// Include the right-hand side in the same exact accumulation as the
// products. After cancellation even an omitted low window can dominate.
fn residual(
    rhs: Scaled,
    a: MatRef<'_, f64>,
    i: usize,
    j: std::ops::Range<usize>,
    x: &[Scaled],
) -> Scaled {
    let one = Scaled::from(1.);
    let terms = j.map(|k| [one, (-a[(i, k)]).into(), x[k]]);
    sum_products(std::iter::once([one, one, rhs]).chain(terms), None)
}

fn checked(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(Error::NumericalInstability {
            detail: "equilibrated solve overflowed finite f64 range".to_owned(),
        });
    }
    Ok(x)
}

fn check_nonzero(nonzero: bool) -> Result<()> {
    if !nonzero {
        return Err(Error::NumericalInstability {
            detail: "equilibrated solve underflowed to zero".to_owned(),
        });
    }
    Ok(())
}
